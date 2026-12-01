"""Generate reproducible tables and scientific charts from saved measurements."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'


def kernel_breakdown(path):
    trace=json.loads(path.read_text())
    totals=defaultdict(float)
    for event in trace['traceEvents']:
        if event.get('cat')!='kernel':continue
        name=event['name'].lower()
        group=('BatchNorm' if ('bn_' in name or 'batch_norm' in name) else
               'Resampling/pooling' if any(x in name for x in ('upsample','adaptive','pool')) else
               'Convolution/GEMM' if any(x in name for x in ('conv','gemm','implicit','winograd','wgrad','dgrad','tensorop')) else 'Other')
        totals[group]+=event.get('dur',0)/1000
    return dict(totals)


def main():
    results=[]
    for p in sorted(OUT.glob('*.json')):
        r=json.loads(p.read_text())
        if 'training_median_ms' in r:results.append(r)
    baseline=next(r for r in results if r['variant']=='reference20' and not r['compiled'] and r['layout']!='nchw')
    rows=[]
    for r in results:
        rows.append(dict(variant=r['variant']+(' NCHW' if r['layout']=='nchw' else ''),compiled=r['compiled'],base=r['config'][0],cat=r['config'][1],
                         parameters=r['parameters'],conv_gmac=r['forward_conv_gmac_per_tile'],
                         train_ms=r['training_median_ms'],train_min_ms=min(r['training_ms']),train_max_ms=max(r['training_ms']),
                         train_tiles_s=r['training_tiles_per_second'],speedup_vs_eager_reference20=baseline['training_median_ms']/r['training_median_ms'],
                         allocated_gib=r['training_memory']['allocated_gib'],reserved_gib=r['training_memory']['reserved_gib'],
                         inference_ms=r['inference']['single']['median_ms'],tta_ms=r['inference']['tta']['median_ms'],
                         setup_seconds=r['setup_seconds']))
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Measured tables','', 'Batch 2; milliseconds per batch; memory in GiB; Conv2d MACs per tile.','',
           '| Variant | Compile | Conv GMAC | Params M | Train ms (block range) | Tiles/s | Allocated | Reserved | Single / TTA ms |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['variant']} | {r['compiled']} | {r['conv_gmac']:.2f} | {r['parameters']/1e6:.3f} | {r['train_ms']:.2f} ({r['train_min_ms']:.2f}–{r['train_max_ms']:.2f}) | {r['train_tiles_s']:.1f} | {r['allocated_gib']:.3f} | {r['reserved_gib']:.3f} | {r['inference_ms']:.2f} / {r['tta_ms']:.2f} |")
    breakdown={p.name:kernel_breakdown(p) for p in OUT.glob('*.trace.json')}
    (OUT/'kernel_breakdown.json').write_text(json.dumps(breakdown,indent=2))
    lines += ['','## Eager profile kernel attribution','',
              'Three training steps. Kernel-name grouping is heuristic; sums use kernel events only, excluding nested CPU/GPU annotations to avoid double counting. Profiling overhead is excluded from benchmark timings.','',
              '| Variant | BatchNorm % | Convolution/GEMM % | Resampling/pooling % | Other % |','|---|---:|---:|---:|---:|']
    for name,d in breakdown.items():
        total=sum(d.values())
        label=name.replace('_eager_nchw.trace.json',' NCHW').replace('_eager.trace.json','')
        lines.append('| '+label+' | '+' | '.join(f'{100*d.get(k,0)/total:.1f}' for k in ('BatchNorm','Convolution/GEMM','Resampling/pooling','Other'))+' |')
    lines += ['','## Short learning checks','',
              'Three epochs, batch 8, 1,790 training and 209 positive validation tiles; these do not establish converged accuracy.','',
              '| Variant | Epoch | Train loss | Val loss | Tile Dice | Pooled recall | Small-target Dice | Train seconds |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    learning=[]
    for p in sorted(OUT.glob('*.learning.json')):
        r=json.loads(p.read_text());learning.append(r)
        for h in r['history']:
            v=h['validation']
            lines.append(f"| {r['variant']} | {h['epoch']} | {h['train_loss']:.4f} | {v['loss']:.4f} | {v['tile_dice']:.4f} | {v['pooled_recall']:.4f} | {v['small_target_tile_dice']:.4f} | {h['train_seconds']:.1f} |")
    lines += ['','## Full-frame checks','',
              '11 held-out files, fixed threshold 0.5, seeded crops and three-view TTA; original targets scored per drawing.','',
              '| Variant | PQ | Pooled Dice | Precision | Recall | FPR | Mean file Dice | Probability prediction s / 11 files |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    frames={}
    for p in sorted(OUT.glob('*.frames.json')):
        r=json.loads(p.read_text());frames[r['variant']]=r;v=r['pixel_metrics']
        seconds=sum(h['inference_including_planning_seconds'] for h in r['files'])
        lines.append(f"| {r['variant']} | {r['pq_metrics']['pq']:.4f} | {v['dice']:.4f} | {v['precision']:.4f} | {v['recall']:.4f} | {v['fpr']:.6f} | {r['mean_file_dice']:.4f} | {seconds:.2f} |")
    if 'reference20' in frames:
        reference={r['file']:r['mean_drawing_dice'] for r in frames['reference20']['files']}
        files=sorted(reference);rng=np.random.default_rng(42)
        indices=rng.integers(0,len(files),size=(5000,len(files)))
        uncertainty={}
        lines += ['','Paired bootstrap over files (5,000 resamples), conditional on these single-seed checkpoints; this does not measure training-seed uncertainty.','',
                  '| Variant vs reference20 | Mean file-Dice delta | Conditional 95% interval |','|---|---:|---:|']
        for name,r in frames.items():
            if name=='reference20':continue
            candidate={v['file']:v['mean_drawing_dice'] for v in r['files']}
            assert set(candidate)==set(reference)
            delta=np.array([candidate[f]-reference[f] for f in files])
            low,high=np.quantile(delta[indices].mean(axis=1),[.025,.975])
            uncertainty[name]=dict(mean_delta=float(delta.mean()),conditional_95_interval=[float(low),float(high)],
                                   resamples=5000,unit='file',file_count=len(files))
            lines.append(f'| {name} | {delta.mean():+.4f} | [{low:+.4f}, {high:+.4f}] |')
        (OUT/'quality_uncertainty.json').write_text(json.dumps(uncertainty,indent=2))
    (HERE/'MEASUREMENTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    eager=[r for r in rows if not r['compiled']]
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    labels=[r['variant'] for r in eager]
    for ax,key,title in zip(axes,['train_ms','allocated_gib','conv_gmac'],
                           ['Training ms / batch (lower is better)','Peak allocated GiB','Conv GMAC / tile']):
        ax.barh(labels,[r[key] for r in eager],color=['#536878' if r['variant']=='reference20' else '#287D8E' for r in eager])
        ax.set_title(title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('RTX 4060 · batch 2 · FP16 AMP · real cached tiles · eager',fontsize=14)
    fig.savefig(OUT/'efficiency_comparison.png',dpi=160);plt.close(fig)
    compiled=[r for r in rows if r['compiled']]
    if compiled:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        labels=[r['variant'] for r in compiled]
        for ax,key,title in zip(axes,['train_ms','allocated_gib'],['Compiled training ms / batch','Peak allocated GiB']):
            ax.barh(labels,[r[key] for r in compiled],color=['#536878' if r['variant']=='reference20' else '#287D8E' for r in compiled])
            ax.set_title(title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        fig.suptitle('RTX 4060 · batch 2 · default compile · model + loss · lower is better')
        fig.savefig(OUT/'compiled_comparison.png',dpi=160);plt.close(fig)
    if learning:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for r in learning:
            epochs=[h['epoch'] for h in r['history']]
            axes[0].plot(epochs,[h['validation']['tile_dice'] for h in r['history']],marker='o',label=r['variant'])
            axes[1].plot(epochs,[h['validation']['loss'] for h in r['history']],marker='o',label=r['variant'])
        axes[0].set_title('Positive-tile validation Dice');axes[1].set_title('Primary-head validation loss')
        for ax in axes:ax.set_xlabel('Epoch');ax.set_xticks([1,2,3]);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Exploratory learning check: one seed, 10% file fraction')
        fig.savefig(OUT/'learning_check.png',dpi=160);plt.close(fig)
    print('\n'.join(lines))


if __name__=='__main__':main()
