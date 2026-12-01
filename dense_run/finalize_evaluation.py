"""Freeze choices on tune, then evaluate them on test without selecting on test."""
import sys,json,time,hashlib,argparse
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
import numpy as np,pandas as pd
VARIANTS=['baseline','grid','overlap128','wide512','local64']
COUNTS=['tp','fp','fn','sum_iou','pixel_tp','pixel_fp','pixel_fn','pixel_tn','one_to_many','many_to_one']

def freeze():
 rows=[];settings={}
 for v in VARIANTS:
  table=pd.read_csv(e.OUT/f'{v}_tune_sweep.csv');r=table.iloc[0]
  settings[v+'_tuned']=dict(variant=v,threshold=float(r.threshold),min_area=int(r.min_area),confidence=float(r.confidence),tune_pq=float(r.pq))
  rows.append(dict(variant=v,**r.to_dict()))
 b=pd.read_csv(e.OUT/'baseline_tune_sweep.csv')
 b=b[b.threshold.round(2).isin([.3,.4,.5,.6,.7])&b.min_area.isin([1,8,25,50])&(b.confidence==0)].sort_values(['pq','min_area'],ascending=[False,True])
 r=b.iloc[0];settings['baseline_original']=dict(variant='baseline',threshold=float(r.threshold),min_area=int(r.min_area),confidence=0.,tune_pq=float(r.pq))
 for key,subset in [('baseline_area_extended',pd.read_csv(e.OUT/'baseline_tune_sweep.csv').query('confidence == 0')),('baseline_confidence_small_area',pd.read_csv(e.OUT/'baseline_tune_sweep.csv').query('min_area <= 50'))]:
  r=subset.sort_values(['pq','min_area'],ascending=[False,True]).iloc[0]
  settings[key]=dict(variant='baseline',threshold=float(r.threshold),min_area=int(r.min_area),confidence=float(r.confidence),tune_pq=float(r.pq))
 chosen=max(VARIANTS,key=lambda v:settings[v+'_tuned']['tune_pq'])+'_tuned'
 settings=dict(selection_time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),selected=chosen,selection_rule='maximum aggregate standard tune PQ; test not scored before freeze',checkpoint_sha256=hashlib.sha256((e.OUT/'dense_best.pth').read_bytes()).hexdigest(),experiments=settings)
 (e.OUT/'frozen_choices.json').write_text(json.dumps(settings,indent=2))
 pd.DataFrame(rows).sort_values('pq',ascending=False).to_csv(e.OUT/'tune_variant_comparison.csv',index=False)
 print(json.dumps(settings,indent=2))

def test():
 frozen=json.loads((e.OUT/'frozen_choices.json').read_text());results=[];detailed=[];objects=[];predictions=[];bootstrap=[]
 for key,cfg in frozen['experiments'].items():
  rows=[];instances=[];preds=[]
  for name in e.SPLIT['test']:
   a,b,c=e.evaluate(e.load_prob(cfg['variant'],name),name,cfg['threshold'],cfg['min_area'],cfg['confidence'],True)
   rows+=a;instances+=b;preds+=c
  df=pd.DataFrame(rows);totals=df[COUNTS].sum().to_dict()
  result=dict(experiment=key,selected_on_tune=key==frozen['selected'],**cfg,**totals,**e.metric(totals))
  file_counts=df.groupby('file')[['tp','fp','fn','sum_iou']].sum()
  result['macro_filename_pq']=float(np.mean([e.metric(r)['pq'] for r in file_counts.to_dict('records')]))
  results.append(result)
  detailed+=df.assign(experiment=key).to_dict('records');objects+=pd.DataFrame(instances).assign(experiment=key).to_dict('records');predictions+=pd.DataFrame(preds).assign(experiment=key).to_dict('records')
  a=df.groupby('file')[COUNTS].sum().reindex(e.SPLIT['test']).to_numpy();rng=np.random.default_rng(42);samples=[]
  for _ in range(2000):
   totals=dict(zip(COUNTS,a[rng.integers(0,len(a),len(a))].sum(0)));samples.append(e.metric(totals))
  boot=pd.DataFrame(samples)
  for metric in ['pq','sq','rq','pixel_iou','pixel_precision','pixel_recall']:
   low,high=boot[metric].quantile([.025,.975]);bootstrap.append(dict(experiment=key,metric=metric,low=low,high=high))
  print(key,result,flush=True)
 pd.DataFrame(results).to_csv(e.OUT/'test_comparison.csv',index=False)
 pd.DataFrame(detailed).to_csv(e.OUT/'test_per_drawing.csv',index=False)
 pd.DataFrame(objects).to_csv(e.OUT/'test_per_instance.csv',index=False)
 pd.DataFrame(predictions).to_csv(e.OUT/'test_per_prediction.csv',index=False)
 pd.DataFrame(bootstrap).to_csv(e.OUT/'test_bootstrap.csv',index=False)
 # Paired filename bootstrap, identical resampling for all settings.
 per=pd.DataFrame(detailed);names=e.SPLIT['test'];base=per[per.experiment=='baseline_original'].groupby('file')[COUNTS].sum().reindex(names).to_numpy()
 paired=[]
 for key in frozen['experiments']:
  if key=='baseline_original':continue
  arr=per[per.experiment==key].groupby('file')[COUNTS].sum().reindex(names).to_numpy();rng=np.random.default_rng(42);delta=[]
  for _ in range(2000):
   ix=rng.integers(0,len(names),len(names));a=e.metric(dict(zip(COUNTS,arr[ix].sum(0))))['pq'];b=e.metric(dict(zip(COUNTS,base[ix].sum(0))))['pq'];delta.append(a-b)
  paired.append(dict(experiment=key,baseline='baseline_original',delta_pq=float(next(r['pq'] for r in results if r['experiment']==key)-next(r['pq'] for r in results if r['experiment']=='baseline_original')),low=float(np.quantile(delta,.025)),high=float(np.quantile(delta,.975)),fraction_positive=float(np.mean(np.array(delta)>0))))
 pd.DataFrame(paired).to_csv(e.OUT/'paired_bootstrap_pq.csv',index=False)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','test']);args=a.parse_args()
 freeze() if args.action=='freeze' else test()
