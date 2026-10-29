"""Create a standalone local single-model notebook from the existing data/report workflow."""
import ast
import re
from pathlib import Path
import nbformat

HERE=Path(__file__).resolve().parent
TARGET=HERE/'Filament_Mixed_IoU_Lovasz.ipynb'

def embedded(cell,name):
    for node in ast.parse(cell.source).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(name)

def assign(name,source):
    assert "'''" not in source
    return name+" = r'''\n"+source+"\n'''\nexec(compile("+name+",'<"+name.lower()+">','exec'))\n"

def build():
    book=nbformat.read(HERE/'Filament_Loss_Functions.ipynb',as_version=4)
    config=book.cells[1].source
    config=config.replace("VARIANTS = ['baseline_bce_dice', 'bce_soft_iou', 'bce_lovasz_hinge']", "VARIANTS = ['bce_iou_lovasz']  # one model, one training run")
    config=config.replace("LOSS_VARIANT = 'baseline_bce_dice'  # set by the three-arm runner, including DDP", "LOSS_VARIANT = 'bce_iou_lovasz'")
    config=config.replace('# Shared BCE coefficient; replace only the overlap objective in each arm.\nBCE_WEIGHT = 0.5',
        '# Exact requested mixture. No loss-value or gradient normalization.\nBCE_WEIGHT = 0.2\nSOFT_IOU_WEIGHT = 0.5\nLOVASZ_WEIGHT = 0.3')
    config=config.replace('RUN_LOSS_BENCHMARK = True','RUN_LOSS_BENCHMARK = False')
    config=config.replace('USE_DDP = True','USE_DDP = False  # local single GPU; optional multi-GPU on Linux/NCCL')
    config=config.replace('tests/loss_function_runs','tests/mixed_loss_runs')
    config=re.sub(r'^LR\s*=.*$', '''LR = 1e-4  # initial rate; CyclicLR controls subsequent optimizer updates
CLR_MIN_LR = 1e-4
CLR_MAX_LR = 5e-3
CLR_HALF_CYCLE_EPOCHS = 2.0  # two epochs up, two down; fixed triangular peaks''',config,flags=re.MULTILINE)
    book.cells[1].source=config
    book.cells[3].source=book.cells[3].source.replace("repo/'tests'/'loss_function_runs'","repo/'tests'/'mixed_loss_runs'").replace('/poc_outputs/loss_function_runs','/poc_outputs/mixed_loss_runs').replace("time.strftime('losses_%Y%m%d_%H%M%S')","time.strftime('mixed_%Y%m%d_%H%M%S')").replace("'BCE_WEIGHT','IOU_SMOOTH'","'BCE_WEIGHT','SOFT_IOU_WEIGHT','LOVASZ_WEIGHT','IOU_SMOOTH'").replace("'LEVELS','LR','USE_AMP'","'LEVELS','LR','CLR_MIN_LR','CLR_MAX_LR','CLR_HALF_CYCLE_EPOCHS','USE_AMP'")
    model=embedded(book.cells[9],'MODEL_SOURCE')
    a=model.index('class PipelineBCEDiceLoss');b=model.index('def lovasz_hinge_per_tile',a)
    model=model[:a]+model[b:]
    a=model.index('class SegmentationLoss')
    model=model[:a]+'''class SegmentationLoss(nn.Module):
    """0.2 BCE + 0.5 soft IoU + 0.3 Lovasz hinge, per tile then equal head mean."""
    def __init__(self,variant=None):
        super().__init__()
        if variant is not None and variant!='bce_iou_lovasz':raise ValueError('This notebook trains the mixed loss only.')
        weights=(BCE_WEIGHT,SOFT_IOU_WEIGHT,LOVASZ_WEIGHT)
        if any(not math.isfinite(w) or w<0 for w in weights) or not math.isclose(sum(weights),1.,abs_tol=1e-7):
            raise ValueError('Loss coefficients must be finite, nonnegative, and sum to one.')
        if not math.isfinite(IOU_SMOOTH) or IOU_SMOOTH<=0:raise ValueError('IoU smoothing must be positive.')
    def forward(self,outputs,targets,return_components=False):
        heads=outputs if isinstance(outputs,(tuple,list)) else (outputs,)
        with torch.autocast(device_type=heads[0].device.type,enabled=False):
            target=targets.float();axes=(1,2,3)
            totals=[];bces=[];ious=[];lovaszes=[];dices=[]
            for z in heads:
                z=z.float();p=z.sigmoid()
                bce=F.binary_cross_entropy_with_logits(z,target,reduction='none').mean(axes)
                intersection=(p*target).sum(axes);mass=p.sum(axes)+target.sum(axes)
                iou=1-(intersection+IOU_SMOOTH)/(mass-intersection+IOU_SMOOTH)
                lovasz=lovasz_hinge_per_tile(z,target) if LOVASZ_WEIGHT else torch.zeros_like(bce)
                # Dice is a diagnostic only; it does not enter this objective.
                dice=1-(2*intersection+1)/(mass+1)
                totals.append((BCE_WEIGHT*bce+SOFT_IOU_WEIGHT*iou+LOVASZ_WEIGHT*lovasz).mean())
                bces.append(bce.mean());ious.append(iou.mean());lovaszes.append(lovasz.mean());dices.append(dice.mean())
            loss=torch.stack(totals).mean()
            parts=dict(bce=torch.stack(bces).mean(),soft_iou_loss=torch.stack(ious).mean(),
                       lovasz_loss=torch.stack(lovaszes).mean(),dice_loss=torch.stack(dices).mean())
        return (loss,parts) if return_components else loss
'''
    book.cells[9].source=assign('MODEL_SOURCE',model)
    training=embedded(book.cells[10],'TRAINING_SOURCE')
    training=training.replace("loss_config=dict(name=LOSS_VARIANT,bce=BCE_WEIGHT,overlap=1-BCE_WEIGHT,", "loss_config=dict(name=LOSS_VARIANT,bce=BCE_WEIGHT,soft_iou=SOFT_IOU_WEIGHT,lovasz=LOVASZ_WEIGHT,")
    training=training.replace("loss_comparison='dice_iou_lovasz_v1'", "loss_recipe='mixed_bce_iou_lovasz_v1'")
    training=training.replace('def epoch_pass(model,loader,optimizer=None,scaler=None):',
        'def epoch_pass(model,loader,optimizer=None,scaler=None,lr_scheduler=None,lr_history=None):')
    training=training.replace('    steps = 0\n    if training:', '''    steps = 0
    amp_skipped=0
    lr_start=optimizer.param_groups[0]['lr'] if training else None
    lr_last_used=lr_start
    if training:''')
    training=training.replace('''                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                steps += 1''','''                used_lr=optimizer.param_groups[0]['lr']
                previous_scale=scaler.get_scale()
                scaler.step(optimizer);scaler.update()
                stepped=scaler.get_scale()>=previous_scale
                optimizer.zero_grad(set_to_none=True)
                if stepped:
                    steps+=1;lr_last_used=used_lr
                    if lr_scheduler is not None:lr_scheduler.step()
                    if lr_history is not None:
                        lr_history.append(dict(update=lr_scheduler.last_epoch if lr_scheduler is not None else steps,
                            lr_used=used_lr,lr_next=optimizer.param_groups[0]['lr']))
                else:amp_skipped+=1''')
    training=training.replace('bce=bce/seen,dice_loss=dice/seen,soft_iou_loss=soft_iou/seen,lovasz_loss=lovasz/seen)',
        "bce=bce/seen,dice_loss=dice/seen,soft_iou_loss=soft_iou/seen,lovasz_loss=lovasz/seen,\n        **(dict(lr_start=lr_start,lr_last_used=lr_last_used,lr_next=optimizer.param_groups[0]['lr'],amp_skipped_updates=amp_skipped) if training else {}))")
    training=training.replace('def train_local():','''def make_lr_scheduler(optimizer,loader):
    if not (math.isfinite(CLR_MIN_LR) and math.isfinite(CLR_MAX_LR) and 0<CLR_MIN_LR<CLR_MAX_LR):
        raise ValueError('Require finite 0 < CLR_MIN_LR < CLR_MAX_LR.')
    if not math.isfinite(CLR_HALF_CYCLE_EPOCHS) or CLR_HALF_CYCLE_EPOCHS<=0:
        raise ValueError('CLR_HALF_CYCLE_EPOCHS must be positive and finite.')
    updates_per_epoch=math.ceil(len(loader)/(BATCH_SIZE//MICRO_BATCH_SIZE))
    if updates_per_epoch<1:raise ValueError('Cyclical LR requires nonempty training data.')
    half_updates=max(1,round(CLR_HALF_CYCLE_EPOCHS*updates_per_epoch))
    scheduler=torch.optim.lr_scheduler.CyclicLR(optimizer,base_lr=CLR_MIN_LR,max_lr=CLR_MAX_LR,
        step_size_up=half_updates,step_size_down=half_updates,mode='triangular',cycle_momentum=False)
    return scheduler,half_updates


def train_local():''')
    training=training.replace("    tune_loader=make_loader('tune')",'''    tune_loader=make_loader('tune')
    scheduler,half_updates=make_lr_scheduler(optimizer,train_loader)
    lr_updates=[]
    if RANK==0:
        print(f'CyclicLR triangular: {CLR_MIN_LR:g} -> {CLR_MAX_LR:g} -> {CLR_MIN_LR:g}; '
              f'{half_updates} successful optimizer updates per half-cycle; Adam momentum unchanged.',flush=True)''')
    training=training.replace('        tr=epoch_pass(execution,train_loader,optimizer,scaler)', '''        lr_history_start=len(lr_updates)
        tr=epoch_pass(execution,train_loader,optimizer,scaler,lr_scheduler=scheduler,
                      lr_history=lr_updates if RANK==0 else None)
        for item in lr_updates[lr_history_start:]:item['epoch']=epoch''')
    training=training.replace("                    loss_recipe='mixed_bce_iou_lovasz_v1'),", "                    loss_recipe='mixed_bce_iou_lovasz_v1',\n                    lr_scheduler_state_dict=scheduler.state_dict(),\n                    lr_schedule=dict(mode='triangular',min_lr=CLR_MIN_LR,max_lr=CLR_MAX_LR,half_cycle_updates=half_updates,cycle_momentum=False)),")
    training=training.replace("            pd.DataFrame(history).to_csv(OUTPUT_DIR/'history.csv',index=False)",
        "            pd.DataFrame(history).to_csv(OUTPUT_DIR/'history.csv',index=False)\n            pd.DataFrame(lr_updates).to_csv(OUTPUT_DIR/'learning_rate_history.csv',index=False)")
    training=training.replace('f" | peak VRAM allocated/reserved=', 'f" | LR {tr[\'lr_start\']:.2e} -> {tr[\'lr_next\']:.2e} | peak VRAM allocated/reserved=')
    training=training.replace("\n        loss_recipe='mixed_bce_iou_lovasz_v1',", "\n        loss_recipe='mixed_bce_iou_lovasz_v1',\n        lr_schedule='CyclicLR_triangular',min_lr=CLR_MIN_LR,max_lr=CLR_MAX_LR,half_cycle_updates=half_updates,")
    book.cells[10].source=assign('TRAINING_SOURCE',training)
    runner=book.cells[11].source
    runner=runner[runner.index('DDP_WORKER_SOURCE ='):].replace('def train_comparison():','def train_experiment():')
    book.cells[11].source='CONFIG_SOURCE = '+repr(config)+'\n'+runner
    book.cells[12].source=book.cells[12].source.replace("table=pd.DataFrame(rows);table['relative_to_baseline']=table.median_step_ms/table.iloc[0].median_step_ms",'table=pd.DataFrame(rows)')
    curve=book.cells[13].source.replace('train_comparison()','train_experiment()')
    curve=curve.replace("        if key=='lovasz_loss' and variant!='bce_lovasz_hinge':continue\n",'')
    curve+='''
weighted=history[['epoch','seconds','train_bce','train_soft_iou_loss','train_lovasz_loss']].copy()
weighted['weighted_bce']=BCE_WEIGHT*weighted.train_bce
weighted['weighted_soft_iou']=SOFT_IOU_WEIGHT*weighted.train_soft_iou_loss
weighted['weighted_lovasz']=LOVASZ_WEIGHT*weighted.train_lovasz_loss
weighted.to_csv(OUTPUT_DIR/'weighted_loss_components.csv',index=False)
display(weighted[['epoch','weighted_bce','weighted_soft_iou','weighted_lovasz']])
lr_history=pd.read_csv(OUTPUT_DIR/LOSS_VARIANT/'learning_rate_history.csv')
lr_history.to_csv(OUTPUT_DIR/'learning_rate_history.csv',index=False)
fig,ax=plt.subplots(figsize=(9,3))
ax.plot(lr_history['update'],lr_history.lr_used)
ax.set(xlabel='Successful optimizer update',ylabel='Learning rate',title='Triangular cyclical LR')
fig.tight_layout();fig.savefig(OUTPUT_DIR/'learning_rate_schedule.png',dpi=140);plt.show()
'''
    book.cells[13].source=curve
    book.cells[23].source='''def evaluate_model():
    global OUTPUT_DIR
    root=OUTPUT_DIR
    try:
        OUTPUT_DIR=root/LOSS_VARIANT
        paths,cost=cache_probabilities()
        scores,per_drawing,objects,post,sweep=evaluate_experiment(paths)
        intervals=bootstrap_test(per_drawing)
        result=dict(paths=paths,per_drawing=per_drawing,objects=objects,post=post,sweep=sweep,intervals=intervals)
        rows=[]
        for name in split['test']:
            rr,_=score_file(np.load(paths['test',name]),name,FROZEN_POSTPROCESS,True)
            rows.extend(rr)
        fixed=pd.DataFrame([dict(model=LOSS_VARIANT,**FROZEN_POSTPROCESS,**aggregate(pd.DataFrame(rows)))])
    finally:
        OUTPUT_DIR=root
    scores.to_csv(root/'heldout_scores.csv',index=False)
    fixed.to_csv(root/'fixed_postprocess_scores.csv',index=False)
    cost.to_csv(root/'inference_cost.csv',index=False)
    intervals.to_csv(root/'heldout_bootstrap.csv')
    display(scores);display(fixed);display(intervals)
    if len(split['test'])<10:print('Few held-out files: bootstrap intervals are unstable.')
    return result,scores,cost

evaluation,scores,inference_cost=evaluate_model()
'''
    gallery=book.cells[24].source.replace("comparison['baseline_bce_dice']","evaluation").replace('result = comparison[variant]','result = evaluation')
    gallery=gallery.replace("'comparison_gallery.png'","'prediction_gallery.png'")
    book.cells[24].source=gallery
    book.cells[0].source='''# Local training: 0.2 BCE + 0.5 soft IoU + 0.3 Lovasz hinge

This notebook trains **one fresh model** with the exact requested mixture. It does not retrain the three comparison arms. Run top to bottom in this repository's `.venv` environment. Dataset discovery works from the repository root or `tests/`; set DATASET_ROOT if needed.

Current comparison settings are copied into the config cell: 12 base/fusion channels, four-level UNet3+, effective/physical batch 16, LR 0.0003, 15 epochs and RUN_FRACTION=0.3. Set RUN_FRACTION=1 for all source files and EPOCHS for a longer run. Compilation, AMP, fused Adam and optional DDP follow the current comparison notebook. On Windows, use one GPU; CUDA DDP requires a supported Linux/NCCL environment. Set USE_DDP=False for explicit single-GPU operation. If CUDA compilation/Triton is unavailable, set COMPILE_MODEL=False.

The loss is computed per tile and averaged equally over all supervised heads:

`L = 0.2 * BCE + 0.5 * (1 - soft_IoU) + 0.3 * binary_Lovasz_hinge`.

Raw logits feed BCE and Lovasz; sigmoid probabilities feed soft IoU. IoU smoothing is 0.5 and the Lovasz margin is 1. Loss math runs in FP32 under AMP. There is no automatic loss rescaling, gradient balancing, instance weighting or skeletonization. Dice is logged only as a diagnostic. `weighted_loss_components.csv` shows scalar contributions; their percentages are not gradient-influence percentages.

Training-only ratio2 labels, the existing dense crop policy, filename-disjoint train/tune/held-out files, unchanged image-only seeded inference and TTA are retained. Checkpoints maximize tune pooled pixel IoU. Postprocessing is chosen on tune files and then frozen before held-out scoring. Previously analyzed validation files are not an untouched final test set. This notebook starts from scratch and does not resume old checkpoints.

Each run creates a new folder under `tests/mixed_loss_runs/`, preserving earlier results. Histories, component curves, elapsed-time/update curves and training costs are saved. Best weights, per-drawing and per-instance reports, tuned postprocessing, held-out PQ/SQ/RQ, a fixed-postprocessing score, filename-bootstrap intervals and a gallery follow. Do not compare raw total loss magnitudes with different objectives. RUN_LOSS_BENCHMARK optionally runs a synthetic eager GPU preflight and is disabled by default.
'''
    book.cells[7].source='''## Exact mixed objective

All three terms act on every supervised head with coefficients 0.2/0.5/0.3. There is no adaptive normalization. Per-tile losses are averaged, then heads are averaged equally. Auxiliary gradients remain active. Binary Lovasz uses sorted margin errors separately within each tile, including empty targets; it is an IoU surrogate, not differentiable instance PQ. [Lovasz paper](https://arxiv.org/abs/1705.08790).
'''
    book.cells[8].source='''### Training and logs

`bce`, `soft_iou_loss`, `lovasz_loss`, and diagnostic `dice_loss` are logged for training and tune data. The optimized total is exactly 0.2/0.5/0.3 of the first three terms. Keep data, architecture and inference settings matched when comparing this run with previous experiments. Loss coefficients, reduction rules, split and physical/effective batch sizes are recorded in the checkpoint and run manifest. Cache preparation is outside training timing; compilation is inside it.

**Cyclical LR is enabled:** a fixed triangular cycle starts at 1e-4, reaches 5e-3 after two nominal epochs, then returns to 1e-4 after two more. Peaks repeat without amplitude decay. Step counts are derived from the selected training crops, physical/effective batch and DDP sampler. The scheduler advances after each successful optimizer update, never on accumulation microbatches, validation, or AMP-skipped updates. Adam betas are unchanged (`cycle_momentum=False`). Epoch logs show starting/next LR; `learning_rate_history.csv` and `learning_rate_schedule.png` show the actual update schedule. Checkpoints save scheduler state. There is no LR finder or automatic LR selection.
'''
    book.cells[25].source='''## Results to share

The run folder contains `history.csv`, `training_cost.csv`, `weighted_loss_components.csv`, `heldout_scores.csv`, `fixed_postprocess_scores.csv`, `heldout_bootstrap.csv`, and `prediction_gallery.png`. The `bce_iou_lovasz/` subfolder contains `best_model.pth`, tune postprocessing search, selected settings, probability maps, per-drawing/per-instance scores and inference costs.

Judge quality by held-out PQ and pixel IoU, precision/recall and split/merge errors, alongside elapsed training time. Filename-bootstrap intervals do not capture variability across training seeds. Repeat a promising result with another seed before changing production training. The original three-arm comparison notebook is unchanged.
'''
    book.cells[0].source=book.cells[0].source.replace('LR 0.0003, 15 epochs','triangular cyclical LR 1e-4–5e-3, 15 epochs')
    for c in book.cells:
        if c.cell_type=='code':c.outputs=[];c.execution_count=None
    nbformat.validate(book);nbformat.write(book,TARGET)
    print(TARGET)

if __name__=='__main__':build()
