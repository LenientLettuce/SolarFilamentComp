"""Post-evaluation error attribution and static figures. No parameter selection."""
import sys,json
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
from frozen_postprocess import extract_instances
import numpy as np,pandas as pd,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
frozen=json.loads((e.OUT/'frozen_choices.json').read_text());cfg=frozen['experiments'][frozen['selected']]
rows=[];border=[]
y,x=np.indices((2048,2048));near=(np.minimum(y%256,255-y%256)<16)|(np.minimum(x%256,255-x%256)<16)
for name in e.SPLIT['test']:
 p=e.load_prob(cfg['variant'],name);lab,_=extract_instances(p,cfg['threshold'],cfg['min_area'],cfg['confidence']);pred=lab>0
 truth=e.truth(name);unions=[np.logical_or.reduce(gt) for _,gt in truth];collective=np.logical_or.reduce(unions)
 for (did,_),target in zip(truth,unions):
  fp=pred&~target
  rows.append(dict(file=name,drawing=did,reported_fp_pixels=int(fp.sum()),fp_annotated_by_other_drawing=int((fp&collective).sum()),remaining_fp_pixels=int((fp&~collective).sum())))
  for region,sel in [('grid_border16',near),('interior',~near)]:
   a=(pred&target&sel).sum();b=(pred&~target&sel).sum();c=(~pred&target&sel).sum()
   border.append(dict(file=name,drawing=did,region=region,tp=a,fp=b,fn=c))
 # This alternative union score is a label-completeness diagnostic, not official PQ.
 a=(pred&collective).sum();b=(pred&~collective).sum();c=(~pred&collective).sum()
 rows.append(dict(file=name,drawing='all_annotators_union_diagnostic',union_tp=a,union_fp=b,union_fn=c))
 print('error attribution',name,flush=True)
pd.DataFrame(rows).to_csv(e.OUT/'false_positive_annotation_attribution.csv',index=False)
pd.DataFrame(border).to_csv(e.OUT/'grid_border_error.csv',index=False)

scores=pd.read_csv(e.OUT/'test_comparison.csv');objects=pd.read_csv(e.OUT/'test_per_instance.csv');preds=pd.read_csv(e.OUT/'test_per_prediction.csv');draw=pd.read_csv(e.OUT/'test_per_drawing.csv')
size=objects.groupby(['experiment','large']).agg(instances=('matched','size'),matched=('matched','sum'),best_iou=('best_iou','mean'),pixel_recall=('foreground_recall','mean'),fragments=('fragments','mean'),oracle_merge_iou=('oracle_fragment_merge_iou','mean')).reset_index();size['instance_recall']=size.matched/size.instances;size.to_csv(e.OUT/'test_by_size.csv',index=False)
errors=[]
for key,g in preds.groupby('experiment'):
 unmatched=g[~g.matched]
 errors.append(dict(experiment=key,unmatched=len(unmatched),no_annotation_overlap=int((~unmatched.overlap_any).sum()),overlap_but_bad_match=int(unmatched.overlap_any.sum()),median_false_component_area=float(unmatched.area.median()),mean_false_component_confidence=float(unmatched.confidence.mean())))
pd.DataFrame(errors).to_csv(e.OUT/'prediction_error_categories.csv',index=False)

names=['baseline_original','baseline_tuned','grid_tuned','local64_tuned','overlap128_tuned','wide512_tuned']
labels=['Original search','Selected filter','Grid only','Local stride 64','Overlap 128','Native 512']
fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
a=scores.set_index('experiment').loc[names]
axes[0].barh(labels,a.pq,color=['#9ba4b0','#168a83','#9ba4b0','#9ba4b0','#5575a2','#c38340']);axes[0].invert_yaxis();axes[0].set_xlabel('Test PQ (higher is better)');axes[0].set_xlim(0,max(a.pq)*1.18)
for i,v in enumerate(a.pq):axes[0].text(v+.003,i,f'{v:.3f}',va='center')
for large,color,lab in [(False,'#5575a2','Small (span ≤256)'),(True,'#c38340','Large (span >256)')]:
 vals=size[size.large==large].set_index('experiment').loc[names].instance_recall
 axes[1].plot(range(len(names)),vals,'o-',label=lab,color=color)
axes[1].set_xticks(range(len(names)),labels,rotation=55,ha='right');axes[1].set_ylabel('Instance recall');axes[1].legend(loc='lower left',fontsize=8);axes[1].set_ylim(0,1)
b=objects[objects.experiment=='baseline_tuned'];w=objects[objects.experiment=='wide512_tuned'];merged=b.merge(w,on=['file','drawing','instance'],suffixes=('_base','_wide'))
axes[2].scatter(merged.best_iou_base,merged.best_iou_wide,c=np.where(merged.large_base,'#c38340','#5575a2'),s=np.where(merged.large_base,38,10),alpha=.7);axes[2].plot([0,1],[0,1],color='gray',lw=1);axes[2].axhline(.5,color='gray',ls=':',lw=1);axes[2].axvline(.5,color='gray',ls=':',lw=1);axes[2].set_xlabel('Best instance IoU: selected filter');axes[2].set_ylabel('Best instance IoU: native 512');axes[2].set_title('Every test annotation; orange = large')
fig.savefig(e.OUT/'evaluation_overview.png',dpi=180);plt.close(fig)

# Gallery selects the largest test annotation by span, independent of method success.
top=objects[objects.experiment=='baseline_tuned'].sort_values(['span','area'],ascending=False).iloc[0]
name=top.file;did=str(top.drawing);j=int(top.instance);gt=next(m for d,m in e.truth(name) if d==did)[j];ys,xs=np.nonzero(gt)
y0=max(0,ys.min()-100);y1=min(2048,ys.max()+101);x0=max(0,xs.min()-100);x1=min(2048,xs.max()+101);sl=np.s_[y0:y1,x0:x1]
image=e.NS['load_gray'](e.IMAGES/name)
fig,axes=plt.subplots(1,4,figsize=(17,5),layout='constrained')
axes[0].imshow(image[sl],cmap='gray',vmin=0,vmax=255);axes[0].contour(gt[sl],levels=[.5],colors=['lime'],linewidths=.8);axes[0].set_title(f'Largest test annotation: {int(top.span)} px')
meta=json.loads((e.OUT/'probabilities'/f'baseline__{name}.json').read_text())
for r in meta['events']:
 yy,xx=r['y']-y0,r['x']-x0
 if yy<y1-y0 and xx<x1-x0 and yy+256>0 and xx+256>0:
  axes[0].add_patch(plt.Rectangle((xx,yy),256,256,fill=False,edgecolor='cyan',alpha=.6,lw=.8))
for ax,v,title in zip(axes[1:],['baseline','wide512','local64'],['Current selective 256','Native 512, stride 256','Local semantic stride 64']):
 p=e.load_prob(v,name);c=frozen['experiments'][v+'_tuned'];lab,_=extract_instances(p,c['threshold'],c['min_area'],c['confidence'])
 ax.imshow(p[sl],cmap='magma',vmin=0,vmax=1);ax.contour(gt[sl],levels=[.5],colors=['lime'],linewidths=.7)
 if (lab[sl]>0).any():ax.contour((lab[sl]>0),levels=[.5],colors=['cyan'],linewidths=.5)
 row=objects[(objects.experiment==v+'_tuned')&(objects.file==name)&(objects.drawing.astype(str)==did)&(objects.instance==j)].iloc[0]
 ax.set_title(title+f'\nbest IoU={row.best_iou:.3f}, fragments={row.fragments}')
axes[0].set_xlim(-.5,x1-x0-.5);axes[0].set_ylim(y1-y0-.5,-.5)
for ax in axes:ax.set_axis_off()
fig.suptitle(name+' | green: annotation; cyan: windows (left), retained prediction contours (others)',fontsize=11)
fig.savefig(e.OUT/'largest_filament_gallery.png',dpi=180);plt.close(fig)

# Tune-only confidence/area response, with the current selection marked.
tune=pd.read_csv(e.OUT/'baseline_tune_sweep.csv');fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
for conf in sorted(tune.confidence.unique()):
 g=tune[(tune.confidence==conf)&(tune.min_area==200)].sort_values('threshold');ax.plot(g.threshold,g.pq,'o-',label=f'Component mean ≥{conf:.2f}')
ax.set_xlabel('Pixel threshold');ax.set_ylabel('Tune PQ');ax.legend();ax.set_title('Lower pixel threshold + component confidence can retain extent')
fig.savefig(e.OUT/'tune_filter_response.png',dpi=180);plt.close(fig)
