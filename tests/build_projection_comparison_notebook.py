"""Rebuild the standalone long-run projection-order notebook after pipeline edits."""
import hashlib
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(__file__).with_name('Filament_UNet3Plus_Projection_Comparison.ipynb')

CONFIG = r'''
from pathlib import Path
import os, sys, json, time, random, hashlib, copy, gc, sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from IPython.display import display

# Both models use exactly these settings; start with one seed, then repeat.
DATA_FRACTION = 0.10             # 0.30 broadens the working cohort
SUBSET_SEED = 42
SEEDS = [42]                     # e.g. [42, 137, 2026] for independent training repeats
BASE_CHANNELS = 20               # local defaults respect BASE/CAT <= 20
CAT_CHANNELS = 20
LEVELS = 5
TILE = 256
EPOCHS = 50                      # equal epochs and optimizer batches, no early stopping
BATCH_SIZE = 8                   # one GPU per run; reduce if needed
LEARNING_RATE = 1e-4
BATCH_NORM_BACKEND = 'native'     # same for BOTH decoder orders; 'cudnn' is the old backend
COMPILE_MODEL = False            # optional default-mode forward+loss compilation
FUSED_ADAM = torch.cuda.is_available()
CUDNN_BENCHMARK = False          # avoid per-shape search cost; enable equally for both if desired
ANNOTATION_POLICY = 'ratio2'
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(4)

DATA_ROOT_OVERRIDE = None        # directory containing train/ and test/, local or Kaggle
SPLIT_PATH_OVERRIDE = None       # otherwise use the embedded repository filename split
RUN_DIR_OVERRIDE = None          # set to an existing experiment directory to resume/extend
RESUME = True                    # restores optimizer, scaler, shuffle + augmentation RNG

RUN_FULL_FRAME_EVALUATION = True
EVALUATE_CHECKPOINTS = ['last']   # optionally ['last', 'best']; primary comparison is fixed-epoch last
INFERENCE_BATCH_SIZE = 4
TTA = True
SEED_BUDGET = 32
BOOTSTRAPS = 2000
VARIANTS = ['resize_first', 'project_first']
FORMAT_VERSION = 1

assert 0 < DATA_FRACTION <= 1 and EPOCHS > 0 and BATCH_SIZE > 0
assert SEEDS and len(set(SEEDS)) == len(SEEDS)
assert BATCH_NORM_BACKEND in ('native', 'cudnn')
assert BASE_CHANNELS > 0 and CAT_CHANNELS > 0 and 2 <= LEVELS <= 5
assert TILE % 2**(LEVELS-1) == 0
assert all(c in ('last','best') for c in EVALUATE_CHECKPOINTS)
'''

BOOTSTRAP = r'''
def source_hash(sources):
    digest = hashlib.sha256()
    for name, content in sorted(sources.items()):
        digest.update(name.encode()); digest.update(content.encode())
    return digest.hexdigest()


def prepare_pipeline_sources():
    local = next((p for p in (Path.cwd(), *Path.cwd().parents)
                  if (p/'pipeline/models.py').is_file()), None)
    if local is None:
        working = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
        local = working / ('projection_pipeline_' + source_hash(PIPELINE_SOURCES)[:12])
        for name, content in PIPELINE_SOURCES.items():
            target = local/'pipeline'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_text(encoding='utf-8') != content:
                raise RuntimeError(f'Embedded source was edited: {target}; use a fresh snapshot directory')
            target.write_text(content, encoding='utf-8')
    if 'pipeline' in sys.modules and Path(sys.modules['pipeline'].__file__).resolve().parent != (local/'pipeline').resolve():
        raise RuntimeError('Another pipeline is already imported. Restart the kernel before changing source roots.')
    sys.path.insert(0, str(local))
    actual = {p.name:p.read_text(encoding='utf-8') for p in (local/'pipeline').glob('*.py')}
    return local, source_hash(actual)


PROJECT_ROOT, PIPELINE_SHA256 = prepare_pipeline_sources()
from pipeline.models import UNet3Plus, FullScaleFusion, UNet3PlusLoss, ModelWithLoss
from pipeline.train import run_epoch, flip_rotate
from pipeline.cache import (CachedFilamentTileDataset, build_cache, default_cache_path,
                            sample_ids_for_source_images, rasterize_segmentation, CODEC)
from pipeline.annotation_policy import prepare_training_annotations
from pipeline.crops import CROP_POLICY
from pipeline.data import fraction_subset, image_ids_for_files
from pipeline.predict import predict_probability
from pipeline.evaluate import encode, score
from PIL import Image
from pycocotools import mask as mask_utils
import cv2

if COMPILE_MODEL and not torch.cuda.is_available():
    print('CPU compilation is possible but slow; eager CPU is better for smoke checks.')
if DEVICE.type == 'cuda':
    torch.cuda.set_device(DEVICE)
    torch.backends.cudnn.benchmark = CUDNN_BENCHMARK
working = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else PROJECT_ROOT/'runs'
RUN_DIR = Path(RUN_DIR_OVERRIDE) if RUN_DIR_OVERRIDE else working/('projection_comparison_' + time.strftime('%Y%m%d_%H%M%S') + '_' + os.urandom(3).hex())
print('Pipeline:', PROJECT_ROOT, '\nSource SHA256:', PIPELINE_SHA256)
print('Device:', DEVICE, '\nExperiment:', RUN_DIR)
print('Both variants:', BATCH_NORM_BACKEND, 'BatchNorm; compile=', COMPILE_MODEL)
'''

MODELS = r'''
class ProjectionFirstFusion(FullScaleFusion):
    """Only upsampling paths move the existing Conv/BN/ReLU before resize."""
    def forward(self, features, target_size):
        paths = []
        th, tw = target_size
        for feature, project in zip(features, self.projections):
            h, w = feature.shape[-2:]
            if h < th and w < tw:
                paths.append(F.interpolate(project(feature), size=target_size,
                                           mode='bilinear', align_corners=False))
            else:
                if h > th or w > tw:
                    feature = F.max_pool2d(feature, (h//th,w//tw), (h//th,w//tw), ceil_mode=True)
                paths.append(project(feature))
        return self.fuse(torch.cat(paths, dim=1))


def architecture_config():
    return dict(base_channels=BASE_CHANNELS, cat_channels=CAT_CHANNELS,
                deep_supervision=True, levels=LEVELS, batch_norm_backend=BATCH_NORM_BACKEND)


def build_comparison_model(variant, architecture):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown fusion order: {variant}')
    model = UNet3Plus(**architecture, fusion_order='resize_first')
    if variant == 'project_first':
        for key, original in list(model.decoders.items()):
            channels = [p[0].in_channels for p in original.projections]
            replacement = ProjectionFirstFusion(channels, model.cat_channels, model.batch_norm_backend)
            replacement.load_state_dict(original.state_dict(), strict=True)
            model.decoders[key] = replacement
    return model


def load_comparison_checkpoint(path, device=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('comparison_format') != FORMAT_VERSION:
        raise ValueError('Not a checkpoint from this comparison notebook')
    model = build_comparison_model(checkpoint['fusion_order'], checkpoint['architecture'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.to(device or DEVICE).to(memory_format=torch.channels_last).eval(), checkpoint


def atomic_torch_save(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temporary); temporary.replace(path)


def capture_rng(generator):
    return dict(torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state(DEVICE) if DEVICE.type=='cuda' else None,
                numpy=np.random.get_state(), python=random.getstate(), shuffle=generator.get_state())


def restore_rng(state, generator):
    torch.set_rng_state(state['torch_cpu']); np.random.set_state(state['numpy'])
    random.setstate(state['python']); generator.set_state(state['shuffle'])
    if DEVICE.type=='cuda' and state['torch_cuda'] is not None:
        torch.cuda.set_rng_state(state['torch_cuda'],DEVICE)
'''

DATA = r'''
def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def discover_data_root():
    annotation = 'MAGFiLO_1.0_Annotations_kaggle2026_train.json'
    if DATA_ROOT_OVERRIDE is not None:
        candidates = [Path(DATA_ROOT_OVERRIDE).expanduser().resolve()]
    else:
        candidates = [p/'MAGFiLO_1.0_Kaggle_2026' for p in (PROJECT_ROOT, Path.cwd(), *Path.cwd().parents)
                      if (p/'MAGFiLO_1.0_Kaggle_2026/train'/annotation).is_file()]
        if not candidates and Path('/kaggle/input').is_dir():
            candidates = [p.parent.parent for p in Path('/kaggle/input').rglob(annotation)
                          if (p.parent/'train_images').is_dir()]
        candidates = sorted(set(p.resolve() for p in candidates))
    if len(candidates) != 1:
        raise ValueError(f'Set DATA_ROOT_OVERRIDE to one dataset root. Found {candidates}')
    root = candidates[0]
    if not (root/'train'/annotation).is_file() or not (root/'train/train_images').is_dir():
        raise FileNotFoundError(root)
    return root


def prepare_data():
    root = discover_data_root()
    annotation = root/'train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
    coco = json.loads(annotation.read_text(encoding='utf-8'))
    saved = json.loads(Path(SPLIT_PATH_OVERRIDE).read_text()) if SPLIT_PATH_OVERRIDE else SAVED_FILE_SPLIT
    split = {k:fraction_subset(saved[k], DATA_FRACTION, SUBSET_SEED) for k in ('train','val')}
    if not split['train'] or not split['val'] or set(split['train']) & set(split['val']):
        raise ValueError('Need nonempty filename-disjoint train / validation sets')
    critical = dict(format=FORMAT_VERSION, pipeline_sha256=PIPELINE_SHA256, split=split,
                    annotation_sha256=sha256_file(annotation), data_fraction=DATA_FRACTION,
                    subset_seed=SUBSET_SEED, tile=TILE, annotation_policy=ANNOTATION_POLICY,
                    crop_policy=CROP_POLICY, cache_codec=CODEC,
                    images={name:sha256_file(root/'train/train_images'/name)
                            for name in sorted(split['train']+split['val'])})
    signature = hashlib.sha256(json.dumps(critical, sort_keys=True).encode()).hexdigest()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR/'data_manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest['signature'] != signature:
            raise ValueError('Data/code/crop configuration changed; use a new RUN_DIR instead of resuming')
        if not Path(manifest['cache']).is_file():
            raise FileNotFoundError('Resume cache is missing; choose a new experiment directory')
    else:
        cache_dir = RUN_DIR/'cache'/os.urandom(6).hex()
        ids = {k:image_ids_for_files(coco, split[k]) for k in split}
        prepared, policy = prepare_training_annotations(annotation, split['train'], cache_dir, ANNOTATION_POLICY)
        cache = default_cache_path(cache_dir, prepared, TILE, dense_image_ids=ids['train'])
        assert not cache.exists(), 'New experiments require a fresh cache'
        built = build_cache(prepared, root/'train/train_images', cache, TILE,
                            source_image_ids=ids['train']+ids['val'], dense_image_ids=ids['train'])
        assert built['skipped_sources']==0
        samples = {k:sample_ids_for_source_images(cache, ids[k], only_positive=True) for k in ids}
        if not all(samples.values()): raise ValueError('No positive tiles in the selected split')
        with sqlite3.connect(f'file:{cache.as_posix()}?mode=ro', uri=True) as connection:
            assert connection.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
            assert {r[0] for r in connection.execute('SELECT DISTINCT source_file FROM sources')} == set(split['train']+split['val'])
            small = {r[0] for r in connection.execute('SELECT sample_id FROM samples WHERE positive_pixels BETWEEN 1 AND 256')}
        manifest = dict(signature=signature, critical=critical, split=split, cache=str(cache),
                        sample_ids=samples, small_val_ids=[s for s in samples['val'] if s in small],
                        cache_build=built, annotation_policy=policy)
        path.write_text(json.dumps(manifest, indent=2))
    print('Files:', {k:len(v) for k,v in split.items()}, 'positive tiles:',
          {k:len(v) for k,v in manifest['sample_ids'].items()})
    return dict(root=root, coco=coco, manifest=manifest)


data = prepare_data()
'''

TRAIN = r'''
def training_spec():
    # EPOCHS deliberately excluded: extending an existing run is supported.
    return dict(architecture=architecture_config(), batch_size=BATCH_SIZE, lr=LEARNING_RATE,
                compile=COMPILE_MODEL, fused_adam=bool(FUSED_ADAM and DEVICE.type=='cuda'), cudnn_benchmark=CUDNN_BENCHMARK,
                data_signature=data['manifest']['signature'], format=FORMAT_VERSION)


def make_loaders(seed):
    manifest = data['manifest']; generator = torch.Generator().manual_seed(seed)
    datasets = dict(train=CachedFilamentTileDataset(manifest['cache'],manifest['sample_ids']['train'],transform=flip_rotate),
                    val=CachedFilamentTileDataset(manifest['cache'],manifest['sample_ids']['val']),
                    small=CachedFilamentTileDataset(manifest['cache'],manifest['small_val_ids']))
    # num_workers=0 permits exact shuffle/augmentation RNG restoration at epoch boundaries.
    kwargs = dict(batch_size=BATCH_SIZE,num_workers=0,pin_memory=DEVICE.type=='cuda')
    loaders = dict(train=DataLoader(datasets['train'],shuffle=True,generator=generator,**kwargs),
                   val=DataLoader(datasets['val'],generator=torch.Generator().manual_seed(seed+1),**kwargs),
                   small=DataLoader(datasets['small'],generator=torch.Generator().manual_seed(seed+2),**kwargs))
    return datasets,loaders,generator


def train_one(variant, seed):
    directory=RUN_DIR/f'seed_{seed}'/variant;directory.mkdir(parents=True,exist_ok=True)
    last_path=directory/'last_training.pt';best_path=directory/'best_model.pth'
    if last_path.exists() and not RESUME:
        raise FileExistsError(f'{last_path}; use RESUME=True or a fresh RUN_DIR')
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=build_comparison_model(variant,architecture_config()).to(DEVICE).to(memory_format=torch.channels_last)
    optimizer=torch.optim.Adam(model.parameters(),lr=LEARNING_RATE,**({'fused':True} if FUSED_ADAM and DEVICE.type=='cuda' else {}))
    scaler=torch.amp.GradScaler(DEVICE.type,enabled=DEVICE.type=='cuda')
    criterion=UNet3PlusLoss()
    datasets,loaders,generator=make_loaders(seed)
    history=[];best=-1.;best_payload=None;first_epoch=1
    # Architecture replacement must not change augmentation RNG streams.
    torch.manual_seed(seed+100000)
    if last_path.exists():
        saved=torch.load(last_path,map_location='cpu',weights_only=False)
        if saved['training_spec']!=training_spec() or saved['fusion_order']!=variant or saved['seed']!=seed:
            raise ValueError('Checkpoint settings differ; start a new RUN_DIR')
        if saved['epoch']>EPOCHS:
            raise ValueError('Checkpoint is beyond requested EPOCHS; only extending the epoch budget is supported')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        history=saved['history'];best=saved['best_dice'];best_payload=saved['best_checkpoint']
        first_epoch=saved['epoch']+1;restore_rng(saved['rng'],generator)
        atomic_torch_save(best_payload,best_path)
        del saved
    training=ModelWithLoss(model,criterion) if COMPILE_MODEL else model
    if COMPILE_MODEL:training=torch.compile(training,mode='default')
    try:
        for epoch in range(first_epoch,EPOCHS+1):
            start=time.monotonic()
            train_metrics=run_epoch(training,loaders['train'],criterion,DEVICE,optimizer,scaler,
                                    desc=f'{variant} seed {seed} epoch {epoch}/{EPOCHS}',return_metrics=True,
                                    model_with_loss=COMPILE_MODEL,legacy_dice=True)
            if DEVICE.type=='cuda':torch.cuda.synchronize(DEVICE)
            train_seconds=time.monotonic()-start
            val_metrics=run_epoch(model,loaders['val'],criterion,DEVICE,desc='validation',return_metrics=True,legacy_dice=True)
            small_metrics=run_epoch(model,loaders['small'],criterion,DEVICE,desc='small targets',return_metrics=True,legacy_dice=True) if len(datasets['small']) else dict(dice=float('nan'),tiles=0)
            row=dict(epoch=epoch,train_seconds=train_seconds,epoch_seconds=time.monotonic()-start,
                     **{'train_'+k:v for k,v in train_metrics.items()},**{'val_'+k:v for k,v in val_metrics.items()},
                     val_small_dice=small_metrics['dice'],val_small_tiles=small_metrics['tiles'])
            history.append(row)
            base=dict(comparison_format=FORMAT_VERSION,fusion_order=variant,architecture=architecture_config(),
                      model_type='unet3plus',in_channels=1,out_channels=1,base_ch=BASE_CHANNELS,cat_channels=CAT_CHANNELS,
                      levels=LEVELS,deep_supervision=True,batch_norm_backend=BATCH_NORM_BACKEND,tile_size=TILE,
                      seed=seed,epoch=epoch,val_dice=val_metrics['dice'],val_iou=val_metrics['iou'],
                      training_spec=training_spec(),training_crops=CROP_POLICY,
                      model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            if val_metrics['dice']>best:
                best=val_metrics['dice'];best_payload=base
            payload=dict(base,optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,
                         best_dice=best,best_checkpoint=best_payload,rng=capture_rng(generator))
            atomic_torch_save(payload,last_path)
            atomic_torch_save(best_payload,best_path)
            pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
            print(f"{variant}: epoch {epoch}, Dice={val_metrics['dice']:.4f}, small={small_metrics['dice']:.4f}, train={train_seconds:.1f}s")
    finally:
        for dataset in datasets.values():dataset.close()
    if not history:raise ValueError('No completed training epochs')
    return dict(variant=variant,seed=seed,epochs=history[-1]['epoch'],best_tile_dice=best,
                last_tile_dice=history[-1]['val_dice'],last_checkpoint=str(last_path),best_checkpoint=str(best_path))


def train_all():
    rows=[]
    for seed in SEEDS:
        for variant in VARIANTS:
            rows.append(train_one(variant,seed))
            if COMPILE_MODEL:torch.compiler.reset()
            gc.collect()
            if DEVICE.type=='cuda':torch.cuda.empty_cache()
    table=pd.DataFrame(rows);table.to_csv(RUN_DIR/'training_summary.csv',index=False)
    return table


training_summary=train_all()
display(training_summary)
'''

EVALUATE = r'''
@torch.inference_mode()
def evaluate_one(variant,seed,which):
    directory=RUN_DIR/f'seed_{seed}'/variant
    path=directory/('last_training.pt' if which=='last' else 'best_model.pth')
    model,metadata=load_comparison_checkpoint(path)
    coco=data['coco'];manifest=data['manifest'];files=manifest['split']['val']
    drawings={};annotations={}
    for image in coco['images']:drawings.setdefault(image['file_name'],[]).append(str(image['id']))
    for ann in coco['annotations']:annotations.setdefault(str(ann['image_id']),[]).append(ann)
    all_predictions={};all_gt={};rows=[];pooled=np.zeros(4,dtype=np.int64)
    for name in files:
        image=np.asarray(Image.open(data['root']/'train/train_images'/name).convert('L'))
        start=time.monotonic()
        probability=predict_probability(model,image,DEVICE,tile=TILE,stride=TILE,batch_size=INFERENCE_BATCH_SIZE,
                                         tta=TTA,inference_mode='seeded',seed_budget=SEED_BUDGET)
        seconds=time.monotonic()-start
        prediction=probability>=.5
        count,labels,_,_=cv2.connectedComponentsWithStats(prediction.astype(np.uint8),connectivity=8)
        predicted=[encode(labels==i) for i in range(1,count)]
        gt=[[encode(rasterize_segmentation(a.get('segmentation',[]),*image.shape)) for a in annotations.get(d,[])]
            for d in drawings[name]]
        counts=np.zeros(4,dtype=np.int64);dices=[]
        for drawing in gt:
            target=mask_utils.decode(mask_utils.merge(drawing)).astype(bool) if drawing else np.zeros_like(prediction)
            tp=np.count_nonzero(prediction & target);fp=np.count_nonzero(prediction & ~target)
            fn=np.count_nonzero(~prediction & target);tn=prediction.size-tp-fp-fn
            counts+=np.array([tp,fp,fn,tn]);dices.append((2*tp+1e-7)/(2*tp+fp+fn+1e-7))
        pooled+=counts;all_predictions[name]=predicted;all_gt[name]=gt
        file_score=score({name:predicted},{name:gt});file_score.pop('matched_ious')
        rows.append(dict(file=name,mean_drawing_dice=float(np.mean(dices)),prediction_seconds=seconds,**file_score))
        # Pixel and instance counts need distinct columns.
        rows[-1].update(pixel_tp=int(counts[0]),pixel_fp=int(counts[1]),pixel_fn=int(counts[2]),pixel_tn=int(counts[3]))
    instance=score(all_predictions,all_gt);instance.pop('matched_ious')
    tp,fp,fn,tn=map(int,pooled)
    result=dict(variant=variant,seed=seed,checkpoint=which,epoch=metadata['epoch'],
                pixel_dice=2*tp/max(2*tp+fp+fn,1),pixel_iou=tp/max(tp+fp+fn,1),
                pixel_precision=tp/max(tp+fp,1),pixel_recall=tp/max(tp+fn,1),fpr=fp/max(fp+tn,1),
                mean_file_dice=float(np.mean([r['mean_drawing_dice'] for r in rows])),
                instance_pq=instance['pq'],prediction_seconds=sum(r['prediction_seconds'] for r in rows))
    pd.DataFrame(rows).to_csv(directory/f'{which}_frame_scores.csv',index=False)
    (directory/f'{which}_frame_summary.json').write_text(json.dumps(result,indent=2))
    return result


def evaluate_all():
    rows=[]
    for seed in SEEDS:
        for variant in VARIANTS:
            for which in EVALUATE_CHECKPOINTS:
                rows.append(evaluate_one(variant,seed,which));gc.collect()
                if DEVICE.type=='cuda':torch.cuda.empty_cache()
    table=pd.DataFrame(rows);table.to_csv(RUN_DIR/'full_frame_scores.csv',index=False)
    return table


if RUN_FULL_FRAME_EVALUATION:
    frame_scores=evaluate_all();display(frame_scores)
'''

REPORT = r'''
def comparison_report():
    histories=[]
    for seed in SEEDS:
        for variant in VARIANTS:
            h=pd.read_csv(RUN_DIR/f'seed_{seed}'/variant/'history.csv')
            h['seed']=seed;h['variant']=variant;histories.append(h)
    history=pd.concat(histories,ignore_index=True)
    history.to_csv(RUN_DIR/'all_history.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for variant,group in history.groupby('variant'):
        for ax,column,title in zip(axes.flat,['val_dice','val_small_dice','train_seconds','train_peak_allocated_gib'],
                                   ['Validation tile Dice','Small-target tile Dice','Training seconds per epoch','Training peak allocated GiB']):
            mean=group.groupby('epoch')[column].mean();std=group.groupby('epoch')[column].std().fillna(0)
            ax.plot(mean.index,mean,label=variant);ax.fill_between(mean.index,mean-std,mean+std,alpha=.15)
            ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend()
    fig.savefig(RUN_DIR/'comparison.png',dpi=160);display(fig);plt.close(fig)
    deltas=[]
    if (RUN_DIR/'full_frame_scores.csv').exists():
        rng=np.random.default_rng(42)
        for seed in SEEDS:
            for which in EVALUATE_CHECKPOINTS:
                a=pd.read_csv(RUN_DIR/f'seed_{seed}'/'resize_first'/f'{which}_frame_scores.csv').set_index('file').sort_index()
                b=pd.read_csv(RUN_DIR/f'seed_{seed}'/'project_first'/f'{which}_frame_scores.csv').set_index('file').sort_index()
                assert a.index.equals(b.index)
                indices=rng.integers(0,len(a),size=(BOOTSTRAPS,len(a)))
                values=(b.mean_drawing_dice-a.mean_drawing_dice).to_numpy()
                low,high=np.quantile(values[indices].mean(axis=1),[.025,.975])
                deltas.append(dict(seed=seed,checkpoint=which,mean_file_dice_delta=values.mean(),
                                   conditional_low=low,conditional_high=high,files=len(a)))
        pd.DataFrame(deltas).to_csv(RUN_DIR/'paired_file_bootstrap.csv',index=False)
        display(pd.DataFrame(deltas))
    notes="""
# Projection order comparison

See training_summary.csv, all_history.csv, comparison.png, full_frame_scores.csv
and per-model checkpoints/frame scores. Both models share data, initialization,
encoder, widths, BatchNorm backend, loss, optimizer, epoch count and shuffle /
augmentation seeds. Only Conv/BN/ReLU placement on upsampling paths changes.

Primary results use fixed-epoch last checkpoints. Best checkpoints use validation
tile Dice for selection and are secondary; validation is not an untouched test
set. Native BatchNorm is used in both models by default. GPU autotuning and
compilation are optional settings applied equally to both. First-epoch times can
include initialization/compilation; compare later epochs and total elapsed cost.

The paired interval resamples files, conditional on each pair of trained models.
It does not capture training-seed variability. Repeat SEEDS before claiming an
accuracy gain, and check precision, recall, FPR, PQ and small-target Dice rather
than Dice alone. Full-frame evaluation uses fixed threshold 0.5, seeded crops,
optional three-view TTA and no area/closing tuning. Prediction timing includes
planning/stitching, excluding image load, instance extraction and metric scoring.

Resume only trusted notebook-generated checkpoints. Resume restores completed
epochs, optimizer/scaler, CPU/CUDA/Python/NumPy RNG and shuffle generator state;
num_workers=0 is intentional. GPU kernels may still be nondeterministic. Set
RUN_DIR_OVERRIDE to this experiment and keep the critical configuration fixed;
EPOCHS may be increased. A fresh experiment builds a fresh cache once; resuming
verifies file/code hashes and reuses that frozen experiment cache.
"""
    (RUN_DIR/'REPORT.md').write_text(notes.strip()+'\n')
    return history


all_history=comparison_report()
print('All outputs:',RUN_DIR)
'''


def main():
    sources = {p.name:p.read_text(encoding='utf-8') for p in sorted((ROOT/'pipeline').glob('*.py'))}
    split = json.loads((ROOT/'splits/split_by_file.json').read_text())
    nb=nbf.v4.new_notebook()
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    nb.cells=[
        md('# UNet3+: projection before upsampling vs reference — longer training\n\n'
           'Run top to bottom locally or on Kaggle (attach the MAGFiLO dataset). This notebook bundles '
           'the current pipeline for standalone Kaggle use and prefers local repository code when available. '
           '**Defaults: 50 epochs per model, BASE=CAT=20, 10% of actual files, native CUDA BatchNorm in both.** '
           'Saved unexecuted; workflow tests use a small synthetic dataset.\n\n'
           'The reference resizes before Conv/BatchNorm/ReLU. The experiment moves that block before '
           'upsampling only. Weights/shapes match, but the learned functions differ: retraining is required. '
           'Production now defaults to projection-first; this comparison explicitly retains both orders. Start with one seed, then repeat '
           'seeds and/or raise the fraction to 30%. Saved outputs support interrupted-run resume.'),
        code(CONFIG.strip()),
        md('## Pipeline snapshot and output folder\n\nRestart the kernel when changing pipeline sources. '
           'To resume after restart, set `RUN_DIR_OVERRIDE` to the printed experiment path. '
           'Keep the other settings fixed; increasing `EPOCHS` is supported.'),
        code('PIPELINE_SOURCES = '+repr(sources)+'\nSAVED_FILE_SPLIT = '+repr(split)+'\n\n'+BOOTSTRAP.strip()),
        md('## The two architectures and checkpoint/RNG helpers\n\nIdentical initial tensor values '
           'for each seed; the projection-first replacement copies all reference weights and buffers. '
           'Use `load_comparison_checkpoint` for experiment resume/evaluation. The ordinary pipeline loader '
           'also supports either order when the checkpoint includes pipeline architecture metadata.'),
        code(MODELS.strip()),
        md('## Prepare the shared actual-data subset and fresh cache\n\nFilename-disjoint train/validation, '
           'training-only ratio2 targets, dense training crops, canonical COCO masks, positive tiles. '
           'New experiments build a new cache and assert zero reused sources. Resumes verify image, '
           'annotation and pipeline hashes. Both variants reuse this one frozen experiment cache.'),
        code(DATA.strip()),
        md('## Train both models for the same epoch/step budget\n\nThe runs are sequential on one device. '
           'No early stopping: primary comparison is the fixed-epoch **last** model, with **best** '
           'validation-tile-Dice checkpoints also saved. `last_training.pt` stores optimizer/scaler and '
           'RNG state. An interruption restarts the unfinished epoch from the last completed checkpoint. '
           'No original checkpoint is overwritten. Training curves also track small-target tiles '
           '(≤256 positive pixels; an area proxy, not a direct filament-width metric).'),
        code(TRAIN.strip()),
        md('## Full-frame validation at a fixed threshold\n\nAll selected validation files, original '
           'drawings scored separately, seeded crops, Hann stitching, optional three-view TTA, '
           'threshold 0.5 and no postprocessing search. Pixel precision/recall/FPR and instance PQ '
           'help expose regressions missed by positive-tile Dice. These are validation results, '
           'not an untouched final test. Set `RUN_FULL_FRAME_EVALUATION=False` to defer this stage.'),
        code(EVALUATE.strip()),
        md('## Curves, repeatability and paired file uncertainty\n\nShading is across-seed standard '
           'deviation (zero for a single seed). Paired file bootstrap intervals are conditional on '
           'each trained pair and do not measure training-seed uncertainty. Compare later-epoch '
           'timing separately from compile/setup overhead; inspect quality and memory together.'),
        code(REPORT.strip()),
    ]
    nb.metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                     language_info=dict(name='python',version='3.11'))
    nbf.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=='code':compile(cell.source,'<notebook-cell>','exec')
    nbf.write(nb,TARGET)
    print(TARGET)


if __name__=='__main__':main()
