"""Tune production TTA maps by PQ, then plot sizes colored by containment.

Exact instance IoUs are calculated from connected-component labels and COCO GT
pixel indices, avoiding repeated full-frame encoding for every area cutoff.
The selected result is independently checked against pipeline.evaluate.score.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

from pipeline.data import load_coco
from pipeline.evaluate import ground_truth, score, encode
from pipeline.predict import probability_to_instances


def components(probability, threshold, close_px):
    binary = (probability >= threshold).astype(np.uint8)
    if close_px:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*close_px+1, 2*close_px+1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return labels, stats[1:, cv2.CC_STAT_AREA].astype(np.int64)


def drawing_tables(gt):
    return {name: [[np.flatnonzero(mask_utils.decode(rle).ravel()) for rle in drawing]
                   for drawing in drawings] for name, drawings in gt.items()}


def sweep(root, gt_pixels, configurations, stage):
    configurations = sorted(set(configurations))
    totals = {c: np.zeros(4, dtype=np.float64) for c in configurations}  # TP,FP,FN,sum IoU
    groups = {}
    for threshold, area, close in configurations:
        groups.setdefault((threshold, close), []).append(area)
    started = time.time()
    for i, (name, drawings) in enumerate(gt_pixels.items()):
        prob = np.load(root / 'probabilities' / f'{name}.npy', mmap_mode='r')
        for (threshold, close), min_areas in groups.items():
            labels, areas = components(prob, threshold, close)
            flat = labels.ravel()
            for drawing in drawings:
                if drawing and len(areas):
                    intersections = np.stack([np.bincount(flat[pixels], minlength=len(areas)+1)[1:]
                                              for pixels in drawing], axis=1)
                    gt_areas = np.array([len(pixels) for pixels in drawing])
                    ious = intersections / (areas[:, None] + gt_areas[None, :] - intersections)
                    pairs = [(float(ious[p,g]), int(p), int(g)) for p,g in zip(*np.nonzero(ious > .5))]
                    pairs.sort(reverse=True)
                else:
                    pairs = []
                for area in min_areas:
                    used_p, used_g, matched = set(), set(), []
                    for iou, p, g in pairs:
                        if areas[p] >= max(area,1) and p not in used_p and g not in used_g:
                            used_p.add(p)
                            used_g.add(g)
                            matched.append(iou)
                    tp = len(matched)
                    fp = int((areas >= max(area,1)).sum()) - tp
                    fn = len(drawing) - tp
                    totals[(threshold,area,close)] += (tp,fp,fn,sum(matched))
        print(f'{stage} {i+1}/{len(gt_pixels)}: {len(configurations)} settings; '
              f'elapsed={time.time()-started:.0f}s', flush=True)
    rows = []
    for (threshold, area, close), (tp,fp,fn,ious) in totals.items():
        denom = tp + .5*fp + .5*fn
        rows.append(dict(threshold=threshold, min_area=area, close_px=close,
                         pq=ious/denom if denom else 1., tp=int(tp), fp=int(fp), fn=int(fn),
                         sum_matched_iou=ious, precision=tp/(tp+fp) if tp+fp else 0.,
                         recall=tp/(tp+fn) if tp+fn else 0.))
    return pd.DataFrame(rows)


def sorted_scores(table):
    return table.sort_values(['pq','close_px','min_area','threshold'],
                             ascending=[False,True,True,True],ignore_index=True)


def chart(raw, tuned, root, post):
    edges = [1,10,25,50,100,200,400,800,1600,3200,6400,12800,np.inf]
    tables = {}
    for variant, instances in [('raw', raw),('tuned',tuned)]:
        rows = []
        for lower, upper in zip(edges[:-1],edges[1:]):
            group = instances[(instances.area_pixels>=lower)&(instances.area_pixels<upper)]
            correct = int(group.correct.sum())
            total = len(group)
            rows.append(dict(size_bin=f'{int(lower):,}–{int(upper)-1:,}' if np.isfinite(upper) else f'{int(lower):,}+',
                             total=total, correct=correct, incorrect=total-correct,
                             fraction_correct=correct/total if total else None,
                             green=correct*2>total))
        tables[variant] = pd.DataFrame(rows)
        tables[variant].to_csv(root / f'{variant}_size_bins.csv',index=False)
    for variants, filename in [(['tuned'],'tuned_prediction_size_correctness.png'),
                               (['raw','tuned'],'raw_vs_tuned_size_correctness.png')]:
        fig, axes = plt.subplots(len(variants),1,figsize=(14,6.8*len(variants)),squeeze=False,
                                 facecolor='#f8fafc')
        for ax, variant in zip(axes[:,0], variants):
            table, instances = tables[variant], raw if variant=='raw' else tuned
            ax.set_facecolor('#f8fafc')
            bars=ax.bar(np.arange(len(table)),table.total,
                        color=['#24956a' if green else '#d65a55' for green in table.green],width=.78)
            for bar,row in zip(bars,table.itertuples()):
                if row.total:
                    ax.annotate(f'{row.fraction_correct:.0%}',
                                (bar.get_x()+bar.get_width()/2,bar.get_height()),
                                xytext=(0,6),textcoords='offset points',ha='center',fontsize=10)
            ax.set_xticks(np.arange(len(table)),table.size_bin,rotation=35,ha='right')
            ax.set(xlabel='Predicted instance area (foreground pixels)',ylabel='Number of predictions',
                   ylim=(0,max(table.total)*1.2))
            ax.grid(axis='y',color='#dbe3ea',alpha=.8)
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            label = 'After PQ-tuned postprocessing' if variant=='tuned' else 'Before postprocessing'
            settings = f'Threshold {post["threshold"]:g}, minimum area {post["min_area"]:,} px, closing radius {post["close_px"]} px' if variant=='tuned' else 'Threshold 0.5, no area filter or closing'
            ax.set_title(f'{label}: {len(instances):,} predictions · {instances.correct.mean():.1%} correct\n{settings}',
                         loc='left',fontsize=13,pad=18)
            ax.legend(handles=[Patch(color='#24956a',label='Majority correct'),
                               Patch(color='#d65a55',label='Majority incorrect / tied')],frameon=False)
        fig.suptitle('Prediction sizes with actual pipeline TTA',x=.08,y=.98,ha='left',
                     fontsize=22,fontweight='bold',color='#16324f')
        fig.text(.08,.025,'Correct = at least 50% of predicted pixels overlap a filament marked by any annotator. '
                 'Bar labels show % correct.\n'
                 '106 validation images; component-selected + seed-centered crops; three-view TTA; Hann blending. '
                 'Overlap correctness is not PQ.',fontsize=9,color='#516478')
        fig.tight_layout(rect=(.02,.08,.99,.94),h_pad=3)
        fig.savefig(root / filename,dpi=180)
        fig.savefig(root / filename.replace('.png','.svg'))
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    root=args.results
    out=root/'postprocessing_tuning'
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(4)
    config=json.loads((root/'configuration.json').read_text())
    files=config['files']
    assert len(list((root/'probabilities').glob('*.npy')))==len(files)
    gt=ground_truth(load_coco(),files)
    pixels=drawing_tables(gt)
    thresholds=[.2,.3,.4,.5,.6,.7,.8,.9]
    coarse_areas=[0,10,25,50,100,200,400,800,1200,1600,2400,3200]
    coarse_configs=list(itertools.product(thresholds,coarse_areas,[0,1,2,3]))
    if (out/'coarse_sweep.csv').exists():
        coarse=pd.read_csv(out/'coarse_sweep.csv')
    else:
        coarse=sorted_scores(sweep(root,pixels,coarse_configs,'coarse'))
        coarse.to_csv(out/'coarse_sweep.csv',index=False)
    best=coarse.iloc[0]
    print('Best coarse:',best.to_dict(),flush=True)
    # Fine search in the neighboring coarse interval, plus expansion at an edge.
    # Cover neighboring high-scoring coarse thresholds, not only the winner.
    centers=sorted(set(float(v) for v in coarse.head(3).threshold))
    ts=sorted(set(round(center+v,4) for center in centers
                  for v in [-.075,-.05,-.025,0,.025,.05,.075] if 0<center+v<1))
    a=float(best.min_area)
    if a==0:
        fine_areas=[0,2,5,10,15]
    else:
        fine_areas=sorted(set(max(0,int(round(a*f))) for f in [.5,.625,.75,.875,1,1.125,1.25,1.5]))
        if a==max(coarse_areas):
            fine_areas += [4800,6400]
    closes=list(range(max(3,int(best.close_px)+1)+1))
    existing=set(coarse_configs)
    fine_configs=[c for c in itertools.product(ts,fine_areas,closes) if c not in existing]
    if (out/'fine_sweep.csv').exists():
        fine=pd.read_csv(out/'fine_sweep.csv')
        completed=set(zip(fine.threshold.round(4),fine.min_area,fine.close_px))
        missing=[c for c in fine_configs if c not in completed]
        if missing:
            extra=sweep(root,pixels,missing,'fine extra')
            fine=sorted_scores(pd.concat([fine,extra],ignore_index=True))
            fine.to_csv(out/'fine_sweep.csv',index=False)
    else:
        fine=sorted_scores(sweep(root,pixels,fine_configs,'fine'))
        fine.to_csv(out/'fine_sweep.csv',index=False)
    combined=sorted_scores(pd.concat([coarse,fine],ignore_index=True).drop_duplicates(['threshold','min_area','close_px']))
    local_best=combined.iloc[0]
    local_thresholds=[round(float(local_best.threshold)+v,4)
                      for v in np.arange(-.1,.10001,.025)
                      if 0<float(local_best.threshold)+v<1]
    local_areas=sorted(set(max(0,int(local_best.min_area)+v) for v in range(-100,101,25)))
    local_configs=list(itertools.product(local_thresholds,local_areas,closes))
    completed=set(zip(combined.threshold.round(4),combined.min_area,combined.close_px))
    if (out/'local_sweep.csv').exists():
        local=pd.read_csv(out/'local_sweep.csv')
    else:
        local=sweep(root,pixels,[c for c in local_configs if c not in completed],'local refinement')
        local.to_csv(out/'local_sweep.csv',index=False)
    combined=sorted_scores(pd.concat([combined,local],ignore_index=True).drop_duplicates(['threshold','min_area','close_px']))
    combined.to_csv(out/'sweep.csv',index=False)
    best=combined.iloc[0]
    post=dict(threshold=float(best.threshold),min_area=int(best.min_area),close_px=int(best.close_px),
              val_pq=float(best.pq),val_files=len(files),stride=256,tta=True,tile_size=256,
              component_filter=config['component_filter'],inference_mode='seeded',seed_budget=32,
              data_fraction=1.,seed=42,
              checkpoint_sha256=config['checkpoint_sha256'],
              note='Selected using full validation PQ; validation-tuned estimate, not independent test performance')
    (root/'best_postprocess.json').write_text(json.dumps(post,indent=2))
    predictions={}
    tuned_rows=[]
    per_image=[]
    for name in files:
        prob=np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r')
        labels,areas=components(prob,post['threshold'],post['close_px'])
        union=np.zeros(prob.size,dtype=bool)
        for drawing in pixels[name]:
            for indices in drawing:
                union[indices]=True
        overlap=np.bincount(labels.ravel()[union],minlength=len(areas)+1)[1:]
        for index,area in enumerate(areas):
            if area>=max(1,post['min_area']):
                tuned_rows.append(dict(file_name=name,instance_id=index+1,area_pixels=int(area),
                                       overlap_pixels=int(overlap[index]),overlap_fraction=float(overlap[index]/area),
                                       correct=bool(overlap[index]*2>=area)))
        # Independent canonical reference scorer for the final selected setting.
        predictions[name]=[encode(m) for m in probability_to_instances(prob,post['threshold'],post['min_area'],post['close_px'])]
        result=score({name:predictions[name]},{name:gt[name]})
        result.pop('matched_ious')
        per_image.append(dict(file_name=name,**result))
    final=score(predictions,gt)
    final.pop('matched_ious')
    assert np.isclose(final['pq'],post['val_pq'],atol=1e-12), (final['pq'],post['val_pq'])
    assert final['tp']==int(best.tp) and final['fp']==int(best.fp) and final['fn']==int(best.fn)
    tuned=pd.DataFrame(tuned_rows)
    tuned.to_csv(out/'tuned_per_instance_correctness.csv',index=False)
    pd.DataFrame(per_image).sort_values(['pq','file_name']).to_csv(out/'tuned_per_image_pq.csv',index=False)
    raw=pd.read_csv(root/'per_instance_correctness.csv')
    raw_result=coarse[(coarse.threshold==.5)&(coarse.min_area==0)&(coarse.close_px==0)].iloc[0].to_dict()
    summary=dict(raw=raw_result,tuned=final,selected_postprocessing=post,
                 evaluated_settings=len(combined),
                 raw_predictions=len(raw),tuned_predictions=len(tuned),
                 raw_containment_correct_fraction=float(raw.correct.mean()),
                 tuned_containment_correct_fraction=float(tuned.correct.mean()),
                 verification='Selected PQ and TP/FP/FN match pipeline.evaluate.score exactly')
    (out/'comparison.json').write_text(json.dumps(summary,indent=2))
    chart(raw,tuned,out,post)
    lines=['# PQ-tuned postprocessing with production TTA','',
           '106 validation images; production component selection, 32 seed-centered crops, three-view TTA, Hann blending.',
           f'Coarse grid plus local fine search evaluated {len(combined)} settings.',
           'Coarse thresholds: '+str(thresholds), 'Coarse area cutoffs: '+str(coarse_areas),
           'Coarse closing radii: 0, 1, 2, 3 pixels.', '',
           f'Raw PQ: {raw_result["pq"]:.8f}; tuned PQ: {final["pq"]:.8f}.',
           f'Selected: threshold {post["threshold"]}, minimum area {post["min_area"]}, closing radius {post["close_px"]}.',
           f'Predictions: {len(raw):,} raw, {len(tuned):,} after tuned postprocessing.',
           f'Foreground containment correctness: {raw.correct.mean():.2%} raw; {tuned.correct.mean():.2%} tuned.',
           'Correctness means at least 50% of a prediction overlaps the union of annotator filament masks; this differs from PQ.',
           'Each prediction is counted once per image.', '',
           'The optimized scorer was independently checked against pipeline.evaluate.score at the selected setting.',
           'Settings were selected on validation; these are validation-tuned scores, not independent test scores.',
           'No model weights were updated. best_postprocess.json can be supplied to pipeline.predict --postprocess.']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
