"""Measure disagreement between independent drawings of the same image."""
import sys,json
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
import numpy as np,pandas as pd
rows=[];sample=np.random.default_rng(42).choice(e.SPLIT['train'],30,replace=False).tolist()
for part,names in [('train_sample30',sample),('tune',e.SPLIT['tune']),('test',e.SPLIT['test'])]:
 for name in names:
  gt=e.truth(name)
  unions=[np.logical_or.reduce(masks) for _,masks in gt]
  union=np.logical_or.reduce(unions)
  for (did,_),target in zip(gt,unions):
   rows.append(dict(split=part,file=name,drawing=did,drawings=len(gt),foreground=int(target.sum()),all_annotator_foreground=int(union.sum()),other_annotator_only_pixels=int((union&~target).sum()),fraction_collective_fg_missing=float((union&~target).sum()/union.sum())))
  print('annotator audit',part,name,flush=True)
pd.DataFrame(rows).to_csv(e.OUT/'annotation_disagreement.csv',index=False)
