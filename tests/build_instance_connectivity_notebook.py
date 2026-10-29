"""Build the local, three-arm loss ablation from the existing tested data/report workflow."""
import ast
from pathlib import Path
import json
import nbformat

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(__file__).with_name('Filament_Instance_Connectivity_Local.ipynb')

def embedded(cell, name):
    for node in ast.parse(cell.source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(name)

def replace(source, before, after):
    if before not in source: raise ValueError('Missing replacement: '+before[:100])
    return source.replace(before,after)

def assignment(name, source):
    """Keep embedded sources readable/editable in Jupyter cells."""
    if "'''" not in source:
        return name+" = r'''\n"+source+"\n'''\n"
    return name+' = '+repr(source)+'\n'

def build():
    book=nbformat.read(Path(__file__).with_name('Filament_Loss_Functions.ipynb'),as_version=4)
    for cell in book.cells:
        if cell.cell_type=='code': cell.outputs=[];cell.execution_count=None
    book.cells[0].source='''# Local filament loss experiment: instance balancing and connectivity

Run top to bottom from this repository's Python environment (`.venv`). No Kaggle service or code ZIP is needed. Dataset discovery works from the repository root or `tests/`; set DATASET_ROOT only if the data lives elsewhere.

Three fresh models start from identical seeded weights and see the same training crop manifest, shuffle order, augmentation, Adam settings and optimizer-update count:

| Arm | Objective per supervised head |
|---|---|
| baseline_bce_dice | 0.30 BCE + 0.70 union Dice |
| instance_dice | 0.30 BCE + 0.70 instance-balanced local Dice |
| instance_dice_cldice | 0.30 BCE + 0.60 instance-balanced local Dice + 0.10 soft-clDice |

The second arm isolates instance balancing. The third replaces 0.10 of the instance-overlap contribution with connectivity supervision. FP and FN weights stay equal; this is not another BCE/Dice blend search. All heads retain equal weighting. Models use the evaluated checkpoint's four-level, base=cat=40, project-first UNet3+ with native BatchNorm. Training starts from scratch, not the already-selected epoch-47 checkpoint.

Defaults: full data, 20 epochs per arm, effective batch 64, physical batch 8 with eight accumulation steps, FP16 AMP on CUDA, no compilation and no DDP. This is intended for an 8 GB RTX 4060. BatchNorm sees physical batches of 8, unlike the original 32 per GPU; the change is identical in all arms. Lower MICRO_BATCH_SIZE if necessary, keeping it a divisor of BATCH_SIZE. The 20-step morphology uses loss recomputation and instance chunking to control memory. Three complete runs may take several hours; a small RUN_FRACTION is only a smoke/exploratory run. Increase EPOCHS after screening.

The original 601 training / 106 validation file split is embedded for standalone local reproducibility. The 106 validation files are divided into tune and held-out files before reading labels. Training alone receives the ratio2 policy and dense crops. Each arm selects its checkpoint by the same tune pixel IoU, tunes postprocessing on tune files, then scores held-out files. These held-out files have been used in prior model analysis, so this is an experimental holdout, not a pristine final test set. Paired bootstrap intervals describe filename uncertainty, not training-seed uncertainty.

Outputs include per-arm checkpoints and histories, loss components, pooled and mean-tile Dice/IoU, PQ/SQ/RQ, split/merge counts, per-instance tables, training and inference costs, fixed-postprocessing scores, paired deltas for all three comparisons, and galleries. Increases in loss magnitude across different objectives do not imply worse learning. Compare quality versus epoch, optimizer updates and elapsed time.
'''
    config=book.cells[1].source
    for a,b in [
        ('RUN_FRACTION = 0.3','RUN_FRACTION = 1.0'),('EPOCHS = 10','EPOCHS = 20'),
        ('BATCH_SIZE = 32','BATCH_SIZE = 64'),('MICRO_BATCH_SIZE = 4','MICRO_BATCH_SIZE = 8'),
        ('BASE_CHANNELS = 4','BASE_CHANNELS = 40'),('CAT_CHANNELS = 4','CAT_CHANNELS = 40'),
        ('LEVELS = 5','LEVELS = 4'),('USE_DDP = True','USE_DDP = False'),
        ("VARIANTS = ['baseline_bce_dice', 'composite']","VARIANTS = ['baseline_bce_dice', 'instance_dice', 'instance_dice_cldice']"),
        ("LOSS_VARIANT = 'composite'","LOSS_VARIANT = 'instance_dice_cldice'"),
        ('BCE_WEIGHT = 0.15','BCE_WEIGHT = 0.30'),('INSTANCE_TVERSKY_WEIGHT = 0.55','INSTANCE_TVERSKY_WEIGHT = 0.70'),
        ('TVERSKY_FP_WEIGHT = 0.7','TVERSKY_FP_WEIGHT = 0.5'),('TVERSKY_FN_WEIGHT = 0.3','TVERSKY_FN_WEIGHT = 0.5'),
        ('CLDICE_WEIGHT = 0.30','CLDICE_WEIGHT = 0.10'),('LOSS_SMOOTH = 1e-6','LOSS_SMOOTH = 0.5  # Tversky(.5,.5) then equals Dice with numerator/denominator smoothing 1'),
    ]: config=replace(config,a,b)
    config += '\nFUSION_ORDER = "project_first"\nBATCH_NORM_BACKEND = "native"\nCLDICE_SMOOTH = 1e-6\n'
    reference=json.loads((ROOT/'splits/split_by_file.json').read_text())
    config+='\nREFERENCE_SPLIT = '+repr(reference)+'\n'
    config=config.replace('# Precision-focused experiment: lower BCE, emphasize instance Tversky (sum=1).',
        '# Symmetric instance Dice; only the connectivity arm uses CLDICE_WEIGHT.')
    config=config.replace('# global physical batch; 4 on one GPU, 2/GPU with two DDP GPUs','# local physical batch; reduce if GPU memory is insufficient')
    config=config.replace('INSTANCE_TVERSKY_WEIGHT = 0.70\n','')
    book.cells[1].source=config
    data=book.cells[3].source
    start=data.index('        shuffled = np.random.default_rng(SEED).permutation(files).tolist()')
    end=data.index("    train, val = original['train'], original['val']",start)
    data=data[:start]+'        original = REFERENCE_SPLIT\n'+data[end:]
    data=data.replace("repo/'tests'/'loss_function_runs'","repo/'tests'/'instance_connectivity_runs'")
    data=data.replace("'LOSS_CHECKPOINTING','INSTANCE_CHUNK_SIZE','BASE_CHANNELS','CAT_CHANNELS',",
        "'LOSS_CHECKPOINTING','INSTANCE_CHUNK_SIZE','BASE_CHANNELS','CAT_CHANNELS','FUSION_ORDER','BATCH_NORM_BACKEND','CLDICE_SMOOTH',")
    data=data.replace("'BCE_WEIGHT','INSTANCE_TVERSKY_WEIGHT',","'BCE_WEIGHT',")
    book.cells[3].source=data
    book.cells[7].source='''## Matched loss ablation

Original annotation identities are retained, including overlaps and disconnected pieces in one annotation. Local instance regions use the visible bounding box plus 16 pixels of background, excluding foreground belonging only to other annotations. Visible instances are averaged within each tile, then tiles are averaged. BCE still supervises the complete tile. Instance smoothing is chosen to match the baseline Dice smoothing on a single-instance full-region target.

soft-clDice uses the same target union and soft morphological skeleton implementation for every active head. Its empty-target fallback penalizes predicted foreground. It encourages continuity but does not count predicted instances or implement differentiable PQ. The no-connectivity arm skips skeletonization entirely.
'''
    book.cells[8].source='''### Loss and memory settings

Baseline and instance-only arms retain 0.30 BCE / 0.70 overlap. The connectivity arm uses 0.30 / 0.60 / 0.10. Keep AUXILIARY_HEAD_WEIGHT=1 for this matched experiment. Loss terms and reductions run in FP32 under AMP; each head's loss and instance chunks can be recomputed during backward. Tune topology strength only after the three-arm result. [clDice](https://arxiv.org/abs/2003.07311)

Batch accumulation preserves effective batch size and weights the final incomplete window by its actual number of samples. It does not reproduce the original larger physical-batch BatchNorm statistics. Seeded initialization and data streams are shared across arms; GPU numerical nondeterminism may still occur.
'''
    old=embedded(book.cells[9],'MODEL_SOURCE')
    model=(ROOT/'pipeline/models.py').read_text(encoding='utf-8').split('\nclass DiceLoss')[0]
    loss=old[old.index('def soft_erode_2d'):]
    loss=replace(loss,'self.instance_weight=INSTANCE_TVERSKY_WEIGHT','self.instance_weight=1.0-BCE_WEIGHT-(CLDICE_WEIGHT if LOSS_VARIANT=="instance_dice_cldice" else 0.0)')
    loss=replace(loss,'self.cldice_weight=CLDICE_WEIGHT','self.cldice_weight=CLDICE_WEIGHT if LOSS_VARIANT=="instance_dice_cldice" else 0.0\n        self.topology_smooth=CLDICE_SMOOTH')
    a=loss.index('    def cldice_loss(');b=loss.index('    def head_components(',a)
    loss=loss[:a]+loss[a:b].replace('self.smooth','self.topology_smooth')+loss[b:]
    loss=replace(loss,'self.cldice_loss(probability, target, target_skeleton))',
        'self.cldice_loss(probability, target, target_skeleton) if self.cldice_weight else probability.new_zeros(()))')
    loss=replace(loss,'target_skeleton = soft_skeleton(target, self.iterations)',
        'target_skeleton = soft_skeleton(target, self.iterations) if self.cldice_weight else torch.empty(0, device=target.device)')
    loss=loss.replace('bce_weight=0.5','bce_weight=0.3')
    loss=loss.replace('PipelineBCEDiceLoss(bce_weight=0.3)','PipelineBCEDiceLoss(bce_weight=BCE_WEIGHT)')
    loss=loss.replace('Default coefficients are 0.15 BCE, 0.55 Tversky, 0.30 clDice on EVERY head.',
        'Shared BCE weight is 0.30. Instance weight is 0.70, or 0.60 with 0.10 clDice.')
    loss=replace(loss,"components = dict(bce=bce, dice_loss=2*loss-bce,",
        "components = dict(bce=bce, dice_loss=(loss-BCE_WEIGHT*bce)/(1-BCE_WEIGHT),")
    model+='\nfrom torch.utils.checkpoint import checkpoint\n'+loss
    model=model.replace('instance_tversky_loss','instance_overlap_loss')
    book.cells[9].source=assignment('MODEL_SOURCE',model)+"\nexec(compile(MODEL_SOURCE,'<model_source>','exec'))\n"
    training=embedded(book.cells[10],'TRAINING_SOURCE')
    training=replace(training,"self.need_instances = LOSS_VARIANT == 'composite'","self.need_instances = LOSS_VARIANT != 'baseline_bce_dice'")
    training=replace(training,'levels=LEVELS).to(DEVICE)','levels=LEVELS, fusion_order=FUSION_ORDER, batch_norm_backend=BATCH_NORM_BACKEND).to(DEVICE).to(memory_format=torch.channels_last)')
    training=training.replace("LOSS_VARIANT=='composite' and AUXILIARY_HEAD_WEIGHT==0","LOSS_VARIANT!='baseline_bce_dice' and AUXILIARY_HEAD_WEIGHT==0")
    training=replace(training,'totals = torch.zeros(10,device=DEVICE,dtype=torch.float64)','totals = torch.zeros(12,device=DEVICE,dtype=torch.float64)')
    training=replace(training,'totals[6:]+=torch.stack','totals[6:10]+=torch.stack')
    training=replace(training,"            del outputs,logits,loss,components,images,masks,instances,regions,valid",'''            tile_tp=(prediction&target).sum((1,2,3)).double()
            tile_fp=(prediction&~target).sum((1,2,3)).double()
            tile_fn=(~prediction&target).sum((1,2,3)).double()
            totals[10]+=torch.where(2*tile_tp+tile_fp+tile_fn>0,2*tile_tp/(2*tile_tp+tile_fp+tile_fn).clamp_min(1),1.).sum()
            totals[11]+=torch.where(tile_tp+tile_fp+tile_fn>0,tile_tp/(tile_tp+tile_fp+tile_fn).clamp_min(1),1.).sum()
            del outputs,logits,loss,components,images,masks,instances,regions,valid''')
    training=replace(training,'tn,bce,instance_tversky,cldice,dice=totals.cpu().tolist()',
        'tn,bce,instance_tversky,cldice,dice,tile_dice,tile_iou=totals.cpu().tolist()')
    training=replace(training,'return dict(loss=loss_sum/seen,iou=',
        'return dict(loss=loss_sum/seen,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,tile_dice=tile_dice/seen,tile_iou=tile_iou/seen,iou=')
    training=replace(training,"levels=LEVELS,deep_supervision=True,in_channels=1,out_channels=1,",
        "levels=LEVELS,deep_supervision=True,in_channels=1,out_channels=1,\n                    fusion_order=FUSION_ORDER,batch_norm_backend=BATCH_NORM_BACKEND,")
    training=training.replace("bce=0.5, dice=0.5","bce=BCE_WEIGHT, dice=1-BCE_WEIGHT")
    training=training.replace('instance_tversky=INSTANCE_TVERSKY_WEIGHT,cldice=CLDICE_WEIGHT',
        'instance_overlap=criterion_config()["instance_overlap"],cldice=criterion_config()["cldice"]')
    training=training.replace('instance_tversky_loss','instance_overlap_loss')
    training+='''
def criterion_config():
    topology=CLDICE_WEIGHT if LOSS_VARIANT=='instance_dice_cldice' else 0.0
    return dict(bce=BCE_WEIGHT,instance_overlap=1-BCE_WEIGHT-topology,cldice=topology)
'''
    book.cells[10].source=assignment('TRAINING_SOURCE',training)+"\nexec(compile(TRAINING_SOURCE,'<training_source>','exec'))\n"
    runner=book.cells[11].source
    runner=runner[runner.index('DDP_WORKER_SOURCE ='):]
    book.cells[11].source=assignment('CONFIG_SOURCE',config)+'\n'+runner
    book.cells[13].source=book.cells[13].source.replace("['loss', 'iou', 'precision', 'recall', 'fpr']","['loss', 'tile_dice', 'iou', 'precision', 'recall', 'fpr']")
    book.cells[13].source+='''
components=['bce','dice_loss','instance_overlap_loss','cldice_loss']
fig,axes=plt.subplots(1,len(components),figsize=(20,4))
for ax,key in zip(axes,components):
    for variant,frame in history.groupby('model',sort=False):
        ax.plot(frame.epoch,frame['train_'+key],label=variant)
    ax.set(xlabel='Epoch',ylabel=key);ax.legend(fontsize=6)
fig.tight_layout();fig.savefig(OUTPUT_DIR/'loss_components.png',dpi=140);plt.show()
for axis in ['seconds','optimizer_steps']:
    fig,ax=plt.subplots(figsize=(8,4))
    for variant,frame in history.groupby('model',sort=False):
        ax.plot(frame[axis],frame.tune_tile_dice,label=variant)
    ax.set(xlabel=axis,ylabel='Tune mean tile Dice');ax.legend()
    fig.tight_layout();fig.savefig(OUTPUT_DIR/f'quality_vs_{axis}.png',dpi=140);plt.show()
'''
    evaluation=book.cells[23].source
    start=evaluation.index('    rng = np.random.default_rng(SEED); samples = []')
    end=evaluation.index('    display(scores)',start)
    evaluation=evaluation[:start]+'''    rng = np.random.default_rng(SEED)
    pairs=[('baseline_bce_dice','instance_dice'),('instance_dice','instance_dice_cldice'),
           ('baseline_bce_dice','instance_dice_cldice')]
    samples={pair:[] for pair in pairs}
    for _ in range(BOOTSTRAPS):
        indices=rng.integers(0,len(split['test']),len(split['test']))
        mm={v:quality(*a[indices].sum(axis=0)) for v,a in arrays.items()}
        for a,b in pairs: samples[a,b].append({k:mm[b][k]-mm[a][k] for k in ['pq','sq','rq']})
    indexed=scores.set_index('model');rows=[]
    for a,b in pairs:
        bounds=pd.DataFrame(samples[a,b]).quantile([.025,.975])
        for metric in ['pq','sq','rq']:
            rows.append(dict(reference=a,candidate=b,metric=metric,delta=indexed.loc[b,metric]-indexed.loc[a,metric],
                             low=bounds.loc[.025,metric],high=bounds.loc[.975,metric]))
    paired=pd.DataFrame(rows)
    paired.to_csv(root/'paired_bootstrap_delta.csv',index=False)
    fixed=[]
    for variant,result in results.items():
        rows=[]
        for name in split['test']:
            rr,_=score_file(np.load(result['paths']['test',name]),name,FROZEN_POSTPROCESS,True)
            rows.extend(rr)
        fixed.append(dict(model=variant,**FROZEN_POSTPROCESS,**aggregate(pd.DataFrame(rows))))
    fixed=pd.DataFrame(fixed);fixed.to_csv(root/'fixed_postprocess_scores.csv',index=False)
    display(fixed)
'''+evaluation[end:]
    book.cells[23].source=evaluation
    gallery=book.cells[24].source.replace("comparison['composite']","comparison['instance_dice_cldice']")
    gallery=gallery.replace('len(names), 3, figsize=(18,5*len(names))','len(names), 1+len(VARIANTS), figsize=(6*(1+len(VARIANTS)),5*len(names))')
    book.cells[24].source=gallery
    book.cells[25].source='''## Reading the results

`comparison_scores.csv` compares held-out results after each arm's tune-only postprocessing selection. `fixed_postprocess_scores.csv` applies one common preset. `paired_bootstrap_delta.csv` includes instance-minus-baseline, connectivity-minus-instance, and connectivity-minus-baseline PQ/SQ/RQ deltas with filename bootstrap intervals. A connectivity claim should use connectivity-minus-instance, not just connectivity-minus-baseline.

Inspect false-positive counts, missed instances, and split/merge relations alongside PQ. Use `history.csv`, `loss_components.png`, `quality_vs_seconds.png` and `quality_vs_optimizer_steps.png` to assess learning efficiency. Raw losses have different meanings across objectives. Confirm promising results with another SEED before promotion to the pipeline. Save the output run folder for review.
'''
    # Regenerate every cell without execution state; preserve existing notebook workflow.
    book.metadata.kernelspec=dict(display_name='Python (.venv)',language='python',name='python3')
    nbformat.validate(book)
    nbformat.write(book,TARGET)
    print(TARGET)

if __name__=='__main__': build()
