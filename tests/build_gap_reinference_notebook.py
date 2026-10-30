"""Build the inference-only experiment, embedding the original scoring definitions."""
import ast
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent


def build():
    source = nbf.read(HERE/'Filament_Mixed_IoU_Lovasz.ipynb', 4)
    cells = []
    def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

    md('''# Gap-centered re-inference: reconnecting filament fragments
Use the existing **bce_iou_lovasz** weights and cached probability maps; no training.
Candidate pairs are distinct baseline components whose closest boundary pixels are within
the chosen Euclidean distance (native image pixels). Successive native **256×256 image crops**
move across that gap, with the original raw /255 input and saved three-view TTA setting.

The **12 pixels is the stride of a directed tile walk**. For each nearby pair,
start from the grid tile containing the first fragment's closest point and move
toward the tile containing the second point, advancing each moving axis by 12 pixels.
If both points are in the same grid tile, walk from a crop centered on the first
point toward a crop centered on the second. Re-run inference at each distinct
position and **stop at the first position that predicts a connection**. A crop
must include both closest points to supply a bridge. Stop unsuccessfully at the
end of the walk or `MAX_JOIN_STRIDES`; never loop indefinitely.

Only new model pixels belonging to the component that joins both original
fragments are added: `delta = shifted_prediction & ~baseline`. Failed positions
add nothing. Reject a joining component if it touches a third original object
inside the crop. Candidate pairs are frozen before the walk, and original pixels
are preserved. Crop predictions are deduplicated across pairs. There is no
neighboring-position search or corridor mask.

Choose settings on the saved **tune** files, including an unchanged baseline candidate.
Freeze that choice, then compare on the saved **test** files with paired file bootstrap
intervals. COCO truth is scored separately per drawing, never as an annotation union.
This is a hypothesis test: shifted context may still fail to predict a connecting path.
An already inspected test split is an exploratory holdout, not fresh validation.''')
    code('''from pathlib import Path
import sys, json, time, hashlib
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
import torch
from PIL import Image
import matplotlib.pyplot as plt
from pycocotools import mask as mask_utils
from pycocotools import mask as mu
from IPython.display import display
from tqdm.auto import tqdm

REPO = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'pipeline/models.py').is_file())
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO/'tests'))
from pipeline.models import load_checkpoint
from pipeline.predict import probability_to_instances
from gap_reinference import prepare_proposals, repair_gaps, binary_instances

RUN = REPO/'tests/mixed_loss_runs/mixed_20261029_225931'
MODEL_DIR = RUN/'bce_iou_lovasz'
DATASET_ROOT = REPO/'MAGFiLO_1.0_Kaggle_2026'  # change if relocated
OUTPUT = REPO/'tests/gap_reinference_runs'/time.strftime('gap_%Y%m%d_%H%M%S')
GAPS = [5, 10, 12, 15, 20, 25, 30]  # boundary-center distances, not empty-pixel count
SHIFT = 12  # each successive tile stride in native pixels
MAX_JOIN_STRIDES = 32  # safety cap per pair; also stop at the target tile
BRIDGE_THRESHOLDS = [.35, .4, .45, .5, .6]  # only NEW pixels; baseline stays fixed

BOOTSTRAPS = 2000
SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(4)
cv2.setNumThreads(1)
print('Device:', DEVICE, '| output:', OUTPUT)''')
    md('## Load exact saved split, baseline settings, and model')
    code('''manifest = json.loads((RUN/'manifest.json').read_text())
split = manifest['split']
assert set(split['tune']).isdisjoint(split['test'])
assert set(split['train']).isdisjoint(split['tune'] + split['test'])
TILE = int(manifest['config']['TILE'])
TTA = bool(manifest['config']['TTA'])
POST = json.loads((MODEL_DIR/'selected_postprocess.json').read_text())
annotation_path = DATASET_ROOT/'train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
assert hashlib.sha256(annotation_path.read_bytes()).hexdigest() == manifest['annotation_sha256'], 'Annotation file changed.'
IMAGE_DIR = DATASET_ROOT/'train/train_images'
coco = json.loads(annotation_path.read_text())
drawings, annotations = defaultdict(list), defaultdict(list)
for d in coco['images']: drawings[d['file_name']].append(d)
for a in coco['annotations']: annotations[str(a['image_id'])].append(a)
paths = {}
for row in json.loads((MODEL_DIR/'probability_index.json').read_text()):
    # Rebase the old absolute paths for portability.
    filename = row['path'].replace('\\\\', '/').split('/')[-1]
    paths[row['split'], row['file']] = MODEL_DIR/'probabilities'/filename
for part in ('tune', 'test'):
    assert split[part] and all(paths[part, f].is_file() and (IMAGE_DIR/f).is_file() for f in split[part])
model, checkpoint = load_checkpoint(MODEL_DIR/'best_model.pth', DEVICE)
OUTPUT.mkdir(parents=True, exist_ok=False)
def save_json(path, obj): path.write_text(json.dumps(obj, indent=2, default=str))
save_json(OUTPUT/'experiment.json', dict(source_run=str(RUN), post=POST, split=split,
    gaps=GAPS, shift=SHIFT, max_join_strides=MAX_JOIN_STRIDES, bridge_thresholds=BRIDGE_THRESHOLDS, tile=TILE, tta=TTA,
    checkpoint_sha256=hashlib.sha256((MODEL_DIR/'best_model.pth').read_bytes()).hexdigest(),
    method='directed_12px_stride_walk_until_first_model_bridge', device=str(DEVICE)))
display(pd.DataFrame([dict(split=p, files=len(split[p])) for p in ('tune','test')]))
print('Frozen baseline postprocessing:', POST)

@torch.inference_mode()
def predict_crop(crop):
    x = torch.from_numpy(np.ascontiguousarray(crop)).float()[None,None].to(DEVICE)/255
    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type=='cuda'):
        prob = model(x).float().sigmoid()
        if TTA:
            prob += model(x.flip(-1)).float().sigmoid().flip(-1)
            prob += model(x.flip(-2)).float().sigmoid().flip(-2)
            prob /= 3
    return prob[0,0].cpu().numpy()

def load_case(part, name):
    probability = np.load(paths[part,name])
    image = np.asarray(Image.open(IMAGE_DIR/name).convert('L'))
    assert image.shape == probability.shape
    masks = probability_to_instances(probability, **POST)
    labels = np.zeros(image.shape, np.int32)
    for i, mask in enumerate(masks, 1): labels[mask] = i
    return image, probability, labels''')
    md('## Original matching and aggregation definitions\nSnapshot from the training notebook: strict IoU > 0.5, original per-drawing truth.')
    tree = ast.parse(source.cells[3].source)
    rle = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'rle')
    scoring = ast.unparse(rle)+'\n\n'+source.cells[21].source+'\n\n'
    tree = ast.parse(source.cells[22].source)
    scoring += '\n\n'.join(ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('coco_truth','quality','aggregate','score_file','size_diagnostics'))
    code(scoring)
    md('## Tune gap distance and bridge threshold with a fixed 12-pixel stride walk\nEach bridge threshold has its own early-stopping walk. A shared crop cache reuses inference across thresholds and pairs. Baseline postprocessing stays fixed. Equal PQ favors no repair, then smaller gaps.')
    code('''configs = [dict(max_gap=0, bridge_threshold=POST['threshold'])]
configs += [dict(max_gap=g, bridge_threshold=t)
            for g in GAPS for t in BRIDGE_THRESHOLDS]
collected = [[] for _ in configs]
costs = []
stride_events = []
for name in tqdm(split['tune'], desc='Tune gap re-inference'):
    image, prob, labels = load_case('tune', name)
    proposal_sets, crop_cache = {}, {}
    for threshold in BRIDGE_THRESHOLDS:
        proposals, cost = prepare_proposals(image, labels, predict_crop, max(GAPS), TILE, SHIFT,
            MAX_JOIN_STRIDES, threshold, crop_cache=crop_cache)
        proposal_sets[threshold] = proposals
        costs.append(dict(split='tune', file=name, bridge_threshold=threshold, **cost))
        stride_events.extend(dict(file=name, bridge_threshold=threshold,
            **{k:v for k,v in p.items() if k!='probability'}) for p in proposals)
    score_cache = {}  # identical repaired masks have identical scores
    for i, cfg in enumerate(configs):
        proposals = proposal_sets.get(cfg['bridge_threshold'], [])
        binary, audit = repair_gaps(labels, proposals, **cfg)
        key = np.packbits(binary).tobytes()
        if key not in score_cache:
            rows, _ = score_file(prob, name, POST, True, pred_instances=binary_instances(binary))
            score_cache[key] = rows
        rows = score_cache[key]
        collected[i].extend(rows)
    pd.DataFrame(costs).to_csv(OUTPUT/'inference_cost.csv',index=False)
    del proposals, proposal_sets, crop_cache
sweep = pd.DataFrame([dict(config_id=i, **cfg, **aggregate(pd.DataFrame(rows)))
                      for i, (cfg, rows) in enumerate(zip(configs, collected))])
sweep = sweep.sort_values(['pq','max_gap','bridge_threshold'],
                         ascending=[False,True,False], kind='stable')
sweep.to_csv(OUTPUT/'tune_sweep.csv', index=False)
pd.DataFrame(stride_events).to_csv(OUTPUT/'tune_stride_events.csv',index=False)
selected = configs[int(sweep.iloc[0].config_id)]
save_json(OUTPUT/'selected_gap_settings.json', selected)  # freeze before test evaluation
display(sweep.head(12))
print('Selected:', selected, '| tune PQ delta:', sweep.iloc[0].pq-sweep.loc[sweep.config_id==0,'pq'].iloc[0])''')
    md('## Held-out baseline versus frozen repair\nSave per-drawing and per-instance scores, masks, merge events, and inference cost. No test threshold sweep.')
    code('''test_rows = {'baseline': [], 'repaired': []}
objects, events, gallery = [], [], []
(OUTPUT/'test_labels').mkdir()
for index, name in enumerate(tqdm(split['test'], desc='Held-out evaluation')):
    image, prob, labels = load_case('test', name)
    if selected['max_gap']:
        proposals, cost = prepare_proposals(image, labels, predict_crop, selected['max_gap'], TILE, SHIFT, MAX_JOIN_STRIDES, selected['bridge_threshold'])
    else:
        proposals, cost = [], dict(candidate_pairs=0, unique_crops=0, model_calls=0, stride_views=0, connected_pairs=0, reinference_seconds=0.)
    start = time.perf_counter()
    binary, audit = repair_gaps(labels, proposals, **selected)
    cost['repair_seconds'] = time.perf_counter()-start
    cost['added_pixels'] = int((binary & (labels==0)).sum())
    cost['accepted_pairs'] = len({(a['a'],a['b']) for a in audit if a['accepted']})
    costs.append(dict(split='test', file=name, **cost))
    events.extend(dict(file=name, **a) for a in audit)
    for method, mask in [('baseline', labels>0), ('repaired', binary)]:
        instances = binary_instances(mask)
        rows, _ = score_file(prob, name, POST, True, pred_instances=instances)
        test_rows[method].extend(rows)
        objects.extend(dict(method=method, **r) for r in size_diagnostics(prob,name,POST,pred_instances=instances))
    _, repaired_labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    np.savez_compressed(OUTPUT/'test_labels'/f'{index}.npz', labels=repaired_labels, filename=name)
    gallery.append(dict(file=name, index=index, added_pixels=cost['added_pixels']))
    del proposals
frames = {method: pd.DataFrame(rows) for method, rows in test_rows.items()}
summary = pd.DataFrame([dict(method=m, **aggregate(f)) for m,f in frames.items()])
for method, frame in frames.items(): frame.to_csv(OUTPUT/f'test_{method}_per_drawing.csv',index=False)
summary.to_csv(OUTPUT/'test_comparison.csv', index=False)
pd.DataFrame(objects).to_csv(OUTPUT/'test_per_instance.csv',index=False)
pd.DataFrame(events).to_csv(OUTPUT/'merge_events.csv',index=False)
pd.DataFrame(costs).to_csv(OUTPUT/'inference_cost.csv',index=False)
# Catch baseline drift from the supplied run before interpreting a gain.
reference = pd.read_csv(MODEL_DIR/'test_scores.csv').iloc[0]
np.testing.assert_allclose(summary.iloc[0][['pq','sq','rq']].astype(float),
                           reference[['pq','sq','rq']].astype(float), rtol=1e-7, atol=1e-9)
display(summary)
display(summary.set_index('method').loc['repaired',['pq','sq','rq']] -
        summary.set_index('method').loc['baseline',['pq','sq','rq']])''')
    md('## Paired uncertainty and visual checks\nResample files together, keeping all drawings of each sampled file. A delta interval spanning zero is inconclusive.')
    code('''cols = ['tp','fp','fn','sum_iou']
arrays = {m:f.groupby('file')[cols].sum().reindex(split['test']).to_numpy() for m,f in frames.items()}
rng = np.random.default_rng(SEED)
samples = []
for _ in range(BOOTSTRAPS):
    ix = rng.integers(0,len(split['test']),len(split['test']))
    values = {m:quality(*a[ix].sum(axis=0)) for m,a in arrays.items()}
    samples.append({f'{m}_{k}':v for m, scores in values.items() for k,v in scores.items()} |
                   {f'delta_{k}':values['repaired'][k]-values['baseline'][k] for k in ('pq','sq','rq')})
intervals = pd.DataFrame(samples).quantile([.025,.975]).T.rename(columns={.025:'low',.975:'high'})
intervals.to_csv(OUTPUT/'paired_bootstrap.csv')
display(intervals)

chosen = sorted(gallery,key=lambda r:-r['added_pixels'])[:6]
fig, axes = plt.subplots(len(chosen),3,figsize=(15,5*len(chosen)),squeeze=False)
for row, item in enumerate(chosen):
    image, prob, labels = load_case('test',item['file'])
    repaired = np.load(OUTPUT/'test_labels'/f"{item['index']}.npz")['labels']>0
    base = labels>0
    for col,(title,mask) in enumerate([('Baseline',base),('Repaired',repaired),('New pixels',repaired & ~base)]):
        ax=axes[row,col];ax.imshow(image,cmap='gray')
        overlay=np.zeros((*image.shape,4),dtype=np.float32);overlay[mask]=(0,1,0,.8)
        ax.imshow(overlay);ax.set_title(f"{item['file']} | {title}");ax.axis('off')
fig.tight_layout();fig.savefig(OUTPUT/'repair_gallery.png',dpi=140,bbox_inches='tight');plt.show()
print('Results:', OUTPUT)
print('The supplied low/high table is a bootstrap interval, not two operating points.')''')
    book = nbf.v4.new_notebook(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')))
    nbf.validate(book)
    path = HERE/'Filament_Gap_Reinference.ipynb'
    nbf.write(book, path)
    return path


if __name__ == '__main__': print(build())
