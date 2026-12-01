"""Frozen checkpoint diagnostics. Never creates an optimizer or calls backward/train."""
import ast, json, time, copy, hashlib, argparse, sys, weakref
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent

def namespace():
    nb=json.loads((OUT/'source_notebook.ipynb').read_text(encoding='utf-8'))
    ns={'__name__':'frozen_analysis'}
    for tag in ['config','tiling','model','components','postprocess','inference','metrics']:
        cell=next(c for c in nb['cells'] if tag in c.get('metadata',{}).get('tags',[]))
        tree=ast.parse(''.join(cell['source']))
        if tag in ['tiling','postprocess','inference']:
            tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        exec(compile(tree,tag,'exec'),ns)
    return ns

NS=namespace()
cv2.setNumThreads(1);torch.set_num_threads(4)
CK=torch.load(OUT/'dense_best.pth',map_location='cpu',weights_only=False)
SPLIT=CK['split']
IMAGES=ROOT/'MAGFiLO_1.0_Kaggle_2026/train/train_images'
ANNPATH=IMAGES.parent/'MAGFiLO_1.0_Annotations_kaggle2026_train.json'
COCO=json.loads(ANNPATH.read_text())
DRAW={}; ANNS={}
for d in COCO['images']:DRAW.setdefault(d['file_name'],[]).append(d)
for a in COCO['annotations']:ANNS.setdefault(str(a['image_id']),[]).append(a)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def model():
    m=NS['UNet3Plus'](CK['base_ch'],CK['cat_channels'],levels=CK['levels']).eval().to(DEVICE)
    m.load_state_dict(CK['model_state_dict'],strict=True)
    return m

@__import__("functools").lru_cache(maxsize=1)
def truth(name):
    mu=NS['mask_utils']; result=[]
    for d in DRAW[name]:
        masks=[]
        for a in ANNS.get(str(d['id']),[]):
            r=mu.merge(mu.frPyObjects(a['segmentation'],d['height'],d['width']))
            masks.append(mu.decode(r).astype(bool))
        result.append((str(d['id']),masks))
    return result

MASK_INDICES={}
def mask_indices(g):
    cached=MASK_INDICES.get(id(g))
    if cached is not None and cached[0]() is g:return cached[1]
    idx=np.flatnonzero(g)
    if len(MASK_INDICES)>2048:MASK_INDICES.clear()
    MASK_INDICES[id(g)]=(weakref.ref(g),idx)
    return idx

def matrix(labels,areas,masks):
    inter=np.zeros((len(areas)-1,len(masks)),np.float64)
    indices=[mask_indices(m) for m in masks]
    ga=np.array([len(idx) for idx in indices])
    flat=labels.ravel()
    for j,idx in enumerate(indices):inter[:,j]=np.bincount(flat[idx],minlength=len(areas))[1:]
    denom=areas[1:,None]+ga[None]-inter
    return np.divide(inter,denom,out=np.zeros_like(inter),where=denom>0),inter,ga

def counts(ious,inter,pa,ga,keep):
    iou=ious[keep];ints=inter[keep];area=pa[keep]
    used_p=set();used_g=set();matched=[]
    for p,g in sorted(zip(*np.nonzero(iou>.5)),key=lambda pg:-iou[pg]):
        if p not in used_p and g not in used_g:used_p.add(p);used_g.add(g);matched.append(iou[p,g])
    rel=ints>=.5*np.minimum(area[:,None],ga[None,:])
    return dict(tp=len(matched),fp=len(area)-len(matched),fn=len(ga)-len(matched),sum_iou=sum(matched),
        one_to_many=int((rel.sum(0)>=2).sum()),many_to_one=int((rel.sum(1)>=2).sum()))

def metric(row):
    tp,fp,fn,s=[row[k] for k in ['tp','fp','fn','sum_iou']];den=tp+.5*(fp+fn)
    r=dict(pq=s/den if den else 1,sq=s/tp if tp else 0,rq=tp/den if den else 1,
           instance_precision=tp/(tp+fp) if tp+fp else 0,instance_recall=tp/(tp+fn) if tp+fn else 0)
    if 'pixel_tp' in row:
        a,b,c,d=[row['pixel_'+k] for k in ['tp','fp','fn','tn']]
        r.update(pixel_iou=a/(a+b+c) if a+b+c else 1,pixel_precision=a/(a+b) if a+b else 0,
                 pixel_recall=a/(a+c) if a+c else 0,pixel_fpr=b/(b+d) if b+d else 0)
    return r

def evaluate(prob,name,threshold,area,confidence=0.,details=False):
    n,lab,stats,_=cv2.connectedComponentsWithStats((prob>=threshold).astype('uint8'),connectivity=8)
    areas=stats[:,cv2.CC_STAT_AREA].astype(np.int64)
    means=np.bincount(lab.ravel(),weights=prob.ravel(),minlength=n)/np.maximum(areas,1)
    keep=(areas[1:]>=area)&(means[1:]>=confidence)
    pred=np.r_[False,keep][lab];rows=[];instances=[];preds=[]
    for did,gt in truth(name):
        iou,inter,ga=matrix(lab,areas,gt);row=counts(iou,inter,areas[1:],ga,keep)
        target=np.logical_or.reduce(gt) if gt else np.zeros_like(pred)
        tp=np.count_nonzero(pred&target);fp=np.count_nonzero(pred&~target);fn=np.count_nonzero(~pred&target)
        row.update(file=name,drawing=did,pixel_tp=tp,pixel_fp=fp,pixel_fn=fn,pixel_tn=pred.size-tp-fp-fn)
        rows.append(row)
        if details:
            sub=iou[keep]; ii=inter[keep]
            matched_p=set();matched_g=set()
            for pidx,gidx in sorted(zip(*np.nonzero(sub>.5)),key=lambda pg:-sub[pg]):
                if pidx not in matched_p and gidx not in matched_g:matched_p.add(pidx);matched_g.add(gidx)
            for j,g in enumerate(gt):
                ys,xs=np.nonzero(g);span=max(np.ptp(ys)+1,np.ptp(xs)+1) if len(ys) else 0
                eligible=(ii[:,j]>.5*areas[1:][keep])
                if len(gt)>1 and len(ii):eligible &= ii.argmax(1)==j
                recovered=ii[eligible,j].sum()
                merged_area=areas[1:][keep][eligible].sum()
                oracle_iou=recovered/(merged_area+ga[j]-recovered) if merged_area+ga[j]-recovered else 0
                instances.append(dict(file=name,drawing=did,instance=j,area=int(ga[j]),span=span,large=span>256,
                    best_iou=float(sub[:,j].max()) if len(sub) else 0,matched=j in matched_g,
                    fragments=int((ii[:,j]>=.5*np.minimum(areas[1:][keep],ga[j])).sum()),
                    oracle_fragment_merge_iou=float(oracle_iou),
                    foreground_recall=float(pred[g].mean()) if g.any() else 0))
            indices=np.flatnonzero(keep)
            for k,p in enumerate(indices):
                best=float(iou[p].max()) if gt else 0
                preds.append(dict(file=name,drawing=did,component=int(p+1),area=int(areas[p+1]),confidence=float(means[p+1]),
                                  best_iou=best,matched=k in matched_p,overlap_any=bool(inter[p].sum()>0)))
    return rows,instances,preds

def sweep_one(prob,name,threshold,areas,confidences):
    n,lab,stats,_=cv2.connectedComponentsWithStats((prob>=threshold).astype('uint8'),connectivity=8)
    sizes=stats[:,cv2.CC_STAT_AREA].astype(np.int64)
    means=np.bincount(lab.ravel(),weights=prob.ravel(),minlength=n)/np.maximum(sizes,1)
    results=[]
    for did,gt in truth(name):
        iou,inter,ga=matrix(lab,sizes,gt)
        for area in areas:
            for conf in confidences:
                r=counts(iou,inter,sizes[1:],ga,(sizes[1:]>=area)&(means[1:]>=conf))
                results.append(dict(file=name,drawing=did,threshold=threshold,min_area=area,confidence=conf,**r))
    return results

def selector():
    if (OUT/'selected_selector.json').exists():return json.loads((OUT/'selected_selector.json').read_text())
    rows=[]
    for i,name in enumerate(SPLIT['tune']):
        image=NS['load_gray'](IMAGES/name)
        # Rasterization exactly as notebook selector tuning; scoring below uses COCO.
        for d in DRAW[name]:
            NS['annotations']=ANNS;objs=NS['raster_instances'](d)
            for j,c in enumerate(NS['SELECTOR_CONFIGS']):
                rows.append(dict(file=name,drawing=d['id'],setting=j,**NS['selector_diagnostics'](image,objs,c)))
        print('selector',i+1,len(SPLIT['tune']),flush=True)
    detail=pd.DataFrame(rows);detail.to_csv(OUT/'selector_tune_per_drawing.csv',index=False)
    cols=[k for k in detail if k not in ['file','drawing','setting']]
    table=detail.groupby(['setting','file'])[cols].mean().groupby('setting').mean()
    table['utility']=.55*table.instance_coverage+.25*table.thin_coverage.fillna(table.instance_coverage)+.1*table.evidence_recall+.1*table.connected_coverage-.15*table.merge_rate-.03*table.background_fraction
    table.to_csv(OUT/'selector_tune_summary.csv')
    chosen=NS['SELECTOR_CONFIGS'][int(table.utility.idxmax())]
    (OUT/'selected_selector.json').write_text(json.dumps(chosen,indent=2));return chosen

@torch.inference_mode()
def predict(m,image,coords,tile=256,tta=True,batch=8,batched_tta=False,initial=None):
    if initial is None:
        total=np.zeros(image.shape,np.float32);weight=np.zeros_like(total)
    else:
        total,weight=initial
    win=np.outer(np.maximum(np.hanning(tile),1e-3),np.maximum(np.hanning(tile),1e-3)).astype('float32')
    pixels=torch.from_numpy(image.copy()).float()/255
    for start in range(0,len(coords),batch):
        chunk=coords[start:start+batch]
        x=torch.stack([pixels[y:y+tile,z:z+tile] for y,z in chunk])[:,None].to(DEVICE)
        if next(m.parameters()).is_contiguous(memory_format=torch.channels_last):x=x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(DEVICE.type,dtype=torch.float16,enabled=DEVICE.type=='cuda'):
            if tta and batched_tta:
                z=m(torch.cat([x,x.flip(-1),x.flip(-2)])).float().sigmoid();a,b,c=z.chunk(3);p=(a+b.flip(-1)+c.flip(-2))/3
            else:
                p=m(x).float().sigmoid()
                if tta:p=(p+m(x.flip(-1)).float().sigmoid().flip(-1)+m(x.flip(-2)).float().sigmoid().flip(-2))/3
        for (y,z),v in zip(chunk,p[:,0].cpu().numpy()):total[y:y+tile,z:z+tile]+=v*win;weight[y:y+tile,z:z+tile]+=win
    return np.divide(total,weight,out=np.zeros_like(total),where=weight>0),weight

def starts(length,tile,stride):return sorted(set(list(range(0,length-tile+1,stride))+[length-tile]))

def local_walk_coords(initial,known,budget=128):
    # Use semantic predictions to group refinement requests. CLAHE remains the
    # base-window selector; it cannot connect unrelated semantic components here.
    evidence=initial>=.25
    labels,stats=NS['group_evidence'](evidence,3)
    groups=[]
    for ident in range(1,len(stats)):
        x,y,w,h,_=map(int,stats[ident])
        patch=evidence[y:y+h,x:x+w]&(labels[y:y+h,x:x+w]==ident)
        area=int(patch.sum())
        if area<16 or float(initial[y:y+h,x:x+w][patch].max())<.5:continue
        yy,xx=np.nonzero(patch)
        box=(y+int(yy.min()),x+int(xx.min()),y+int(yy.max())+1,x+int(xx.max())+1)
        groups.append((float(initial[y:y+h,x:x+w][patch].sum()),ident,box))
    selected=[];events=[]
    for _,ident,box in sorted(groups,reverse=True):
        y,x,b,r=box
        if max(b-y,r-x)>256:
            support=evidence&(labels==ident)
            path=NS['dense_walk'](dict(mask=support,box=box,area=int(support.sum())))
        elif not any(yy<=y and xx<=x and yy+256>=b and xx+256>=r for yy,xx in known|set(selected)):
            path=[NS['clamp_coord']((y+b-256)//2,(x+r-256)//2,evidence.shape)]
        else:path=[]
        for c in path:
            if c in known or c in selected:continue
            selected.append(c);events.append(dict(group=ident,y=c[0],x=c[1],span=max(b-y,r-x)))
            if len(selected)>=budget:return selected,events
    return selected,events

@torch.inference_mode()
def infer(m,image,variant,sel,name=None):
    t=time.perf_counter();evidence,labels,stats=NS['candidate_regions'](image,sel)
    selector_seconds=time.perf_counter()-t
    schedule_seconds=0.;network_seconds=0.
    if variant in ['baseline','grid','local64']:
        base=[c for c in NS['grid_coords'](image.shape) if evidence[c[0]:c[0]+256,c[1]:c[1]+256].any()]
        nt=time.perf_counter();p,w=predict(m,image,base);network_seconds+=time.perf_counter()-nt
        if variant in ['baseline','local64']:
            if name is not None and variant=='baseline':np.savez_compressed(OUT/'probabilities'/f'grid__{name}.npz',prob=p.astype('float16'))
            rt=time.perf_counter()
            if variant=='local64':extra,events=local_walk_coords(p,set(base))
            else:
                ev=evidence|(p>=.25);lab,st=NS['group_evidence'](ev,8)
                extra,events=NS['refinement_coords'](ev,lab,st,set(base),128)
            schedule_seconds=time.perf_counter()-rt
            nt=time.perf_counter();p,w=predict(m,image,extra,initial=(p*w,w));network_seconds+=time.perf_counter()-nt
        else:extra=[];events=[]
    else:
        tile,stride={'overlap128':(256,128),'wide512':(512,256),'wide384':(384,192)}[variant]
        base=[(y,x) for y in starts(image.shape[0],tile,stride) for x in starts(image.shape[1],tile,stride)
              if evidence[y:y+tile,x:x+tile].any()]
        extra=[];events=[]
        nt=time.perf_counter();p,w=predict(m,image,base,tile,batch=4 if tile>256 else 8);network_seconds+=time.perf_counter()-nt
    return p,dict(variant=variant,base_tiles=len(base),added_tiles=len(extra),tiles=len(base)+len(extra),
                   seconds=time.perf_counter()-t,selector_seconds=selector_seconds,schedule_seconds=schedule_seconds,
                   network_and_stitch_seconds=network_seconds,covered_fraction=float((w>0).mean()),cap_reached=len(extra)>=128),events,w

def run_cache(variants,parts):
    sel=selector();m=model()
    # Eval-only BN folding is separately checked in benchmark before use; keep reference weights here.
    folder=OUT/'probabilities';folder.mkdir(exist_ok=True)
    records=[]
    for variant in variants:
        for part in parts:
            for i,name in enumerate(SPLIT[part]):
                path=folder/f'{variant}__{name}.npz';meta=path.with_suffix('.json')
                if path.exists() and meta.exists():continue
                image=NS['load_gray'](IMAGES/name)
                p,cost,events,w=infer(m,image,variant,sel,name)
                np.savez_compressed(path,prob=p.astype('float16'))
                meta.write_text(json.dumps(dict(split=part,file=name,**cost,events=events),indent=2))
                print(variant,part,i+1,len(SPLIT[part]),round(cost['seconds'],2),cost['tiles'],flush=True)
    for path in folder.glob('*.json'):records.append(json.loads(path.read_text()))
    pd.DataFrame([{k:v for k,v in r.items() if k!='events'} for r in records]).to_csv(OUT/'inference_cost.csv',index=False)

def load_prob(variant,name):return np.load(OUT/'probabilities'/f'{variant}__{name}.npz')['prob'].astype('float32')

def tune(variants):
    allsummary=[]
    for variant in variants:
        rows=[]
        for i,name in enumerate(SPLIT['tune']):
            p=load_prob(variant,name)
            for t in np.round(np.arange(.2,.801,.05),2):rows.extend(sweep_one(p,name,float(t),[1,8,25,50,100,200],[0.,.65,.75]))
            print('sweep',variant,i+1,flush=True)
        df=pd.DataFrame(rows);df.to_csv(OUT/f'{variant}_tune_sweep_detail.csv',index=False)
        summary=df.groupby(['threshold','min_area','confidence'])[['tp','fp','fn','sum_iou']].sum().reset_index()
        summary=pd.concat([summary,pd.DataFrame([metric(r) for r in summary.to_dict('records')])],axis=1)
        summary.sort_values(['pq','min_area','threshold','confidence'],ascending=[False,True,True,True],inplace=True)
        summary.to_csv(OUT/f'{variant}_tune_sweep.csv',index=False)
        allsummary.append(dict(variant=variant,**summary.iloc[0].to_dict()))
    pd.DataFrame(allsummary).sort_values('pq',ascending=False).to_csv(OUT/'tune_variant_comparison.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['cache','tune','selector']);ap.add_argument('--variants',nargs='+',default=['baseline','overlap128','wide512']);ap.add_argument('--parts',nargs='+',default=['tune']);a=ap.parse_args()
    if a.action=='cache':run_cache(a.variants,a.parts)
    elif a.action=='tune':tune(a.variants)
    else:selector()
