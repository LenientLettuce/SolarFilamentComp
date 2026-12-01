"""Full-dataset annotation EDA; run with .venv/Scripts/python.exe eda/annotation_agreement/analyze.py.

Only reads source data. Outputs metrics and figures beside this script.
Drawing IDs are treated as opaque: their prefixes are not documented rater identities.
"""
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import json, hashlib
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools import mask as mu

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
IMAGES = SOURCE.parent / 'train_images'
cv2.setNumThreads(1)
coco = json.loads(SOURCE.read_text())
drawings, anns = defaultdict(list), defaultdict(list)
for d in coco['images']:
    drawings[d['file_name']].append(d)
for a in coco['annotations']:
    anns[str(a['image_id'])].append(a)

def raster(d):
    aa = anns[str(d['id'])]
    rr = [mu.merge(mu.frPyObjects(a['segmentation'], d['height'], d['width'])) for a in aa]
    union = mu.decode(mu.merge(rr)).astype(bool) if rr else np.zeros((d['height'], d['width']), bool)
    return aa, rr, union

def safe(a, b):
    return float(a / b) if b else float('nan')

def distances(target, source):
    if not target.any():
        return np.full(int(source.sum()), np.inf)
    return cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[source]

def maximum_matches(edges):
    """Maximum cardinality bipartite matching, including overlapping GT instances."""
    matched = {}
    def visit(i, seen):
        for j in np.flatnonzero(edges[i]):
            j = int(j)
            if j in seen:
                continue
            seen.add(j)
            if j not in matched or visit(matched[j], seen):
                matched[j] = i
                return True
        return False
    for i in range(len(edges)):
        visit(i, set())
    return len(matched)

pair_rows, object_rows, drawing_rows, frame_rows = [], [], [], []
for fi, (name, ds) in enumerate(sorted(drawings.items())):
    if len(ds) < 2:
        continue
    rasters = [raster(d) for d in ds]
    votes = np.sum([r[2] for r in rasters], axis=0)
    frame_rows.append(dict(file=name, drawings=len(ds), all_union_pixels=int((votes>0).sum()),
                           unanimous_pixels=int((votes==len(ds)).sum()), disputed_pixels=int(((votes>0)&(votes<len(ds))).sum())))
    for d, (aa, rr, u) in zip(ds, rasters):
        drawing_rows.append(dict(file=name, drawing=d['id'], instances=len(aa), area=int(u.sum())))
    for ia, ib in combinations(range(len(ds)), 2):
        da, db = ds[ia], ds[ib]
        aa, ra, a = rasters[ia]
        ab, rb, b = rasters[ib]
        area_a, area_b = int(a.sum()), int(b.sum())
        intersection, union = int((a & b).sum()), int((a | b).sum())
        dab, dba = distances(b, a), distances(a, b)
        iou = np.asarray(mu.iou(ra, rb, [0]*len(rb))) if ra and rb else np.zeros((len(ra),len(rb)))
        areas_a, areas_b = np.array(mu.area(ra)), np.array(mu.area(rb))
        ints = iou * (areas_a[:,None] + areas_b[None,:]) / (1+iou)
        # A relation requires >=10% of the smaller instance and >=20 shared pixels.
        relation = (ints >= .1 * np.minimum(areas_a[:,None], areas_b[None,:])) & (ints >= 20)
        nmatch = maximum_matches(iou > .5)
        row = dict(file=name, drawing_a=da['id'], drawing_b=db['id'], n_a=len(aa), n_b=len(ab),
                   area_a=area_a, area_b=area_b, intersection=intersection, union=union,
                   iou=safe(intersection,union), dice=safe(2*intersection,area_a+area_b),
                   area_ratio=safe(min(area_a,area_b),max(area_a,area_b)),
                   coverage_a=safe(intersection,area_a), coverage_b=safe(intersection,area_b),
                   match_iou50=nmatch, instance_f1_iou50=safe(2*nmatch,len(aa)+len(ab)),
                   unmatched_a=int((~relation.any(axis=1)).sum()), unmatched_b=int((~relation.any(axis=0)).sum()),
                   multi_relation_a=int((relation.sum(axis=1)>1).sum()), multi_relation_b=int((relation.sum(axis=0)>1).sum()),
                   mean_distance=safe(dab.sum()+dba.sum(),area_a+area_b),
                   p95_distance=float(np.quantile(np.concatenate([dab,dba]),.95)))
        for tolerance in [3,10,25]:
            row[f'near_{tolerance}px'] = safe((dab<=tolerance).sum()+(dba<=tolerance).sum(),area_a+area_b)
            row[f'exclusive_beyond_{tolerance}px'] = safe((dab>tolerance).sum()+(dba>tolerance).sum(),area_a+area_b-2*intersection)
        # Per-instance support from the other drawing's union, allowing split/merge differences.
        for side, this_anns, rr, areas, other_r, other_u, ii, rel in [
            ('a',aa,ra,areas_a,rb,b,iou,relation), ('b',ab,rb,areas_b,ra,a,iou.T,relation.T)]:
            other_union = mu.merge(other_r) if other_r else None
            for k, (ann,r,area) in enumerate(zip(this_anns,rr,areas)):
                overlap = int(mu.area(mu.merge([r,other_union],intersect=True))) if other_union else 0
                bx,by,bw,bh = mu.toBbox(r)
                object_rows.append(dict(file=name,drawing=da['id'] if side=='a' else db['id'],
                    other_drawing=db['id'] if side=='a' else da['id'],annotation=ann['id'],category=ann['category_id'],
                    area=int(area),span=float(max(bw,bh)),center_radius=float(np.hypot(bx+bw/2-1024,by+bh/2-1024)/950),
                    union_coverage=safe(overlap,int(area)),best_iou=float(ii[k].max()) if ii.shape[1] else 0,
                    relations=int(rel[k].sum())))
        pair_rows.append(row)
    if len(frame_rows)%25==0:
        print(f'Processed {len(frame_rows)}/296 repeated frames',flush=True)

pairs, objects, frames, draws = map(pd.DataFrame,[pair_rows,object_rows,frame_rows,drawing_rows])
for name, df in [('pairs',pairs),('instances',objects),('frames',frames),('drawings',draws)]:
    df.to_csv(OUT/f'{name}.csv',index=False)
per_frame = pairs.groupby('file').agg(mean_iou=('iou','mean'),min_iou=('iou','min'),mean_dice=('dice','mean'),near_10px=('near_10px','mean')).reset_index()
per_frame.to_csv(OUT/'per_frame.csv',index=False)
review = pairs.sort_values('iou').drop_duplicates('file').copy()
review['priority'] = review.iou.map(lambda x: 'urgent' if x < .25 else ('review' if x < .5 else 'lower'))
review.to_csv(OUT/'review_queue.csv',index=False)
objects['size_bin'] = pd.cut(objects.area,[0,100,500,2000,10000,np.inf],labels=['<100','100-499','500-1999','2000-9999','10000+'],right=False)
objects['radius_bin'] = pd.cut(objects.center_radius,[0,.5,.8,1,2],labels=['center <0.5R','0.5-0.8R','0.8-1R','>1R'],right=False)
for col in ['size_bin','category','radius_bin']:
    objects.groupby(col,observed=True).agg(comparisons=('area','size'),median_best_iou=('best_iou','median'),
        matched_iou50=('best_iou',lambda x:(x>.5).mean()),little_support=('union_coverage',lambda x:(x<.1).mean()),
        median_coverage=('union_coverage','median')).to_csv(OUT/f'by_{col}.csv')
# Bootstrap whole images, preserving within-image dependence of three-rater pairs.
rng = np.random.default_rng(42)
means = per_frame.mean_iou.to_numpy()
boot = means[rng.integers(0,len(means),(10000,len(means)))].mean(axis=1)
summary = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),unique_images=len(drawings),
    drawing_records=len(coco['images']),annotation_records=len(coco['annotations']),
    drawing_multiplicity=dict(Counter(map(len,drawings.values()))),repeated_frames=len(frames),pairs=len(pairs),
    pair_iou_quantiles=pairs.iou.quantile([0,.1,.25,.5,.75,.9,1]).to_dict(),
    mean_pair_iou=float(pairs.iou.mean()),image_weighted_mean_iou=float(means.mean()),
    image_bootstrap_mean_iou_95ci=np.quantile(boot,[.025,.975]).tolist(),
    pair_iou_below_025=int((pairs.iou<.25).sum()),pair_iou_below_05=int((pairs.iou<.5).sum()),
    mean_pair_dice=float(pairs.dice.mean()),median_near_3px=float(pairs.near_3px.median()),
    median_near_10px=float(pairs.near_10px.median()),median_near_25px=float(pairs.near_25px.median()),
    pooled_disputed_fraction=float(frames.disputed_pixels.sum()/frames.all_union_pixels.sum()),
    pooled_exclusive_beyond10=float(((pairs.area_a+pairs.area_b-2*pairs.intersection)*pairs.exclusive_beyond_10px).sum()/(pairs.area_a+pairs.area_b-2*pairs.intersection).sum()),
    instance_comparisons=len(objects),instance_little_support_fraction=float((objects.union_coverage<.1).mean()),
    instance_zero_overlap_fraction=float((objects.union_coverage==0).mean()),instance_iou50_fraction=float((objects.best_iou>.5).mean()),
    instance_multi_relation_fraction=float((objects.relations>1).mean()),
    pairs_with_multi_relation_fraction=float(((pairs.multi_relation_a+pairs.multi_relation_b)>0).mean()),
    median_instance_f1=float(pairs.instance_f1_iou50.median()),
    metadata_inconsistent_frames=sum(len({(d['width'],d['height'],d.get('date_captured'),d.get('url')) for d in ds})>1 for ds in drawings.values() if len(ds)>1))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(12,9))
axs[0,0].hist(pairs.iou,bins=np.linspace(0,1,21),color='#3574a7',edgecolor='white')
axs[0,0].axvline(pairs.iou.median(),color='#dc7233',label=f'Median {pairs.iou.median():.3f}')
axs[0,0].set(xlabel='Same-image foreground IoU',ylabel='Annotation pairs',title=f'All {len(pairs)} pairs / {len(frames)} images');axs[0,0].legend()
axs[0,1].scatter(pairs.area_ratio,pairs.iou,s=14,alpha=.45)
axs[0,1].set(xlabel='Smaller / larger annotated area',ylabel='Foreground IoU',title='Area imbalance accompanies disagreement')
vals=[pairs.dice,pairs.near_3px,pairs.near_10px,pairs.near_25px]
axs[1,0].boxplot(vals,tick_labels=['Exact Dice','Within 3 px','Within 10 px','Within 25 px'],showfliers=False)
axs[1,0].set(ylabel='Symmetric fraction of foreground supported',ylim=(0,1.03),title='How much does spatial tolerance recover?')
gb=objects.groupby('size_bin',observed=True).best_iou.apply(lambda x:(x>.5).mean())
axs[1,1].bar(gb.index.astype(str),gb,color='#3574a7')
axs[1,1].set(xlabel='Instance area (pixels)',ylabel='Fraction with counterpart IoU > 0.5',ylim=(0,1),title='Small instances are harder to agree on')
fig.tight_layout();fig.savefig(OUT/'overview.png',dpi=160);plt.close(fig)

def gallery(rows, filename):
    fig,axes=plt.subplots(len(rows),3,figsize=(15,5*len(rows)),squeeze=False)
    for axes_row, (_,row) in zip(axes, rows.iterrows()):
        ds={str(d['id']):d for d in drawings[row.file]}
        aa,ra,a=raster(ds[row.drawing_a]);ab,rb,b=raster(ds[row.drawing_b])
        gray=cv2.imread(str(IMAGES/row.file),cv2.IMREAD_GRAYSCALE)
        yy,xx=np.nonzero(a|b);pad=60
        y0,y1=max(0,int(yy.min())-pad),min(2048,int(yy.max())+pad+1)
        x0,x1=max(0,int(xx.min())-pad),min(2048,int(xx.max())+pad+1)
        for ax in axes_row:
            ax.imshow(gray,cmap='gray',vmin=0,vmax=255);ax.set(xlim=(x0,x1),ylim=(y1,y0));ax.axis('off')
        for ax,rr,color,title in [(axes_row[0],ra,'#27def4','Drawing A'),(axes_row[1],rb,'#ff5bd1','Drawing B')]:
            for r in rr:
                for contour in cv2.findContours(mu.decode(r),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                    q=contour[:,0,:];ax.plot(q[:,0],q[:,1],color=color,lw=.9)
            ax.set_title(f'{title}: {len(rr)} instances',fontsize=11)
        overlay=np.zeros((*a.shape,4),np.float32)
        overlay[a&~b]=[0,.85,1,.85];overlay[b&~a]=[1,.2,.75,.85];overlay[a&b]=[1,.85,0,.85]
        axes_row[2].imshow(overlay);axes_row[2].set_title(f'IoU {row.iou:.3f}; within 10 px {row.near_10px:.1%}',fontsize=11)
        axes_row[0].text(0,-.05,row.file,transform=axes_row[0].transAxes,fontsize=10)
    fig.suptitle('Cyan = A only | Magenta = B only | Gold = overlap. Native 2048-pixel coordinates.',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(OUT/filename,dpi=140);plt.close(fig)

# Lowest pair per image avoids triplicate examples from the same frame.
unique=pairs.sort_values('iou').drop_duplicates('file')
gallery(unique.head(4),'worst_examples.png')
gallery(pd.concat([unique.iloc[[len(unique)//2]],unique.tail(1)]),'typical_and_best.png')
topology=pairs.assign(multi=pairs.multi_relation_a+pairs.multi_relation_b).sort_values(['multi','iou'],ascending=[False,False]).drop_duplicates('file').head(3)
gallery(topology,'split_merge_examples.png')
print(json.dumps(summary,indent=2),flush=True)
