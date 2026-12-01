"""Perfect-copy-of-one-annotator reference under the model's pooled PQ scorer.

Each image contributes ONE predicted drawing, scored against all its reference
drawings including itself. Averaging candidate counts with weight 1/n_drawings
avoids overweighting images merely because more candidate drawings exist.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.data import load_coco,drawings_by_file
from pipeline.evaluate import ground_truth,score_drawing,score

FIELDS=['tp','fp','fn','sum_iou']


def metrics(values):
    tp,fp,fn,ious=(float(x) for x in values)
    denominator=tp+.5*fp+.5*fn
    return dict(pq=ious/denominator if denominator else 1.,tp=tp,fp=fp,fn=fn,
                sum_matched_iou=ious,denominator=denominator)


def choose_best_pooled(candidates):
    """Optimize pooled PQ over the finite set of existing drawings per image.

    Fractional programming: maximize sum(IoU - q*denominator), update q.
    This uses ground truth to choose drawings and is an optimistic oracle.
    """
    q=0.
    chosen={}
    for iteration in range(100):
        total=np.zeros(4)
        for name,values in candidates.items():
            denominators=values[:,0]+.5*values[:,1]+.5*values[:,2]
            index=int(np.argmax(values[:,3]-q*denominators))
            chosen[name]=index
            total+=values[index]
        new_q=metrics(total)['pq']
        if abs(new_q-q)<1e-13:
            return chosen,total,iteration+1
        q=new_q
    raise RuntimeError('Pooled reference selection did not converge')


def summarize(candidates,seed):
    expected=np.sum([values.mean(axis=0) for values in candidates.values()],axis=0)
    rng=np.random.default_rng(seed)
    samples=np.zeros((20000,4))
    for values in candidates.values():
        samples+=values[rng.integers(0,len(values),len(samples))]
    denom=samples[:,0]+.5*samples[:,1]+.5*samples[:,2]
    sampled_pq=np.divide(samples[:,3],denom,out=np.ones_like(denom),where=denom>0)
    chosen,best,iterations=choose_best_pooled(candidates)
    return dict(files=len(candidates),
                random_drawing_expected_counts_pooled=metrics(expected),
                random_drawing_monte_carlo=dict(assignments=20000,mean_pq=float(sampled_pq.mean()),
                                                selection_95_percent_range=np.quantile(sampled_pq,[.025,.975]).tolist(),
                                                note='Variation from which annotator is copied, not a statistical confidence interval'),
                best_existing_drawing_oracle=metrics(best),oracle_iterations=iterations),chosen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    root=args.results
    out=root/'annotator_self_reference'
    out.mkdir(exist_ok=True)
    repo=Path(__file__).resolve().parents[1]
    metadata=json.loads((repo/'Current_Best_Model/audit/checkpoint_metadata.json').read_text())
    files=sorted(metadata['split']['val'])
    coco=load_coco()
    ids=drawings_by_file(coco)
    gt=ground_truth(coco,files)
    candidates,events,rows={ },[],[]
    for name in files:
        values=[]
        for candidate_index,prediction in enumerate(gt[name]):
            accumulated=np.zeros(4)
            for reference_index,target in enumerate(gt[name]):
                result=score_drawing(target,prediction)
                v=np.array([result['tp'],result['fp'],result['fn'],sum(result['ious'])],dtype=float)
                if candidate_index==reference_index:
                    assert result['tp']==len(prediction) and result['fp']==result['fn']==0
                    assert np.isclose(v[3],len(prediction))
                accumulated+=v
                events.append(dict(file_name=name,predicted_drawing=ids[name][candidate_index],
                                   reference_drawing=ids[name][reference_index],
                                   self_reference=candidate_index==reference_index,
                                   n_drawings=len(gt[name]),**dict(zip(FIELDS,v))))
            values.append(accumulated)
            rows.append(dict(file_name=name,candidate_index=candidate_index,
                             predicted_drawing=ids[name][candidate_index],n_drawings=len(gt[name]),
                             weight_for_expected_counts=1/len(gt[name]),**metrics(accumulated)))
        candidates[name]=np.array(values)
    pd.DataFrame(events).to_csv(out/'every_candidate_reference_comparison.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'candidate_drawing_scores.csv',index=False)
    events_table=pd.DataFrame(events)
    strict=json.loads((root/'annotator_pq/summary.json').read_text())['validation']['strict_instance_pq']
    cross=events_table[~events_table.self_reference]
    assert np.isclose(cross.sum_iou.sum(),2*strict['sum_matched_iou'])
    assert int(cross.tp.sum())==2*strict['tp']
    scopes={'all_validation':candidates,
            'multiply_annotated_validation':{name:v for name,v in candidates.items() if len(v)>1},
            'singly_annotated_validation':{name:v for name,v in candidates.items() if len(v)==1}}
    summary={}
    choices=[]
    for index,(scope,part) in enumerate(scopes.items()):
        summary[scope],selected=summarize(part,42+index)
        # Verify that picking one candidate per image reproduces the canonical
        # model scorer exactly, with no weighting or duplicated candidates.
        actual=score({name:gt[name][choice] for name,choice in selected.items()},
                     {name:gt[name] for name in selected})
        assert np.isclose(actual['pq'],summary[scope]['best_existing_drawing_oracle']['pq'],atol=1e-12)
        for name,choice in selected.items():
            choices.append(dict(scope=scope,file_name=name,candidate_index=choice,
                                drawing_id=ids[name][choice]))
        assert np.isclose(summary[scope]['random_drawing_expected_counts_pooled']['tp']+
                          summary[scope]['random_drawing_expected_counts_pooled']['fn'],
                          sum(len(d) for name in part for d in gt[name]))
    tuned=root/'postprocessing_tuning/tuned_per_image_pq.csv'
    if tuned.exists():
        table=pd.read_csv(tuned)
        for scope,part in scopes.items():
            t=table[table.file_name.isin(part)]
            summary[scope]['tuned_model_reference']=metrics([t.tp.sum(),t.fp.sum(),t.fn.sum(),(t.sq*t.tp).sum()])
    pd.DataFrame(choices).to_csv(out/'best_existing_drawing_choices.csv',index=False)
    summary['method']=dict(predictions='Exactly copy one original annotator drawing per image; preserve original filament instances.',
                           references='Score against every drawing of that image, including the copied drawing.',
                           matching='Canonical pipeline.evaluate.score_drawing; one-to-one matches require IoU > 0.5; unmatched instances count as FP/FN.',
                           random_reference='Uniformly choose one candidate drawing independently per image. Expected counts use candidate weight 1/n_drawings.',
                           pooling='Sum TP, FP, FN and matched IoUs over references, then compute PQ. Do not average drawing PQ values.',
                           oracle='Select one existing drawing per image to maximize global pooled PQ; labels are used to select it.',
                           limitation='Perfect-copy human references and the oracle are diagnostics, not a proven upper bound on achievable model PQ. Single-annotator images yield a self-reference score of 1.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# Perfect-copy annotator reference under the model evaluation','',
           '| Validation scope | Images | Random-drawing reference PQ | Best existing-drawing oracle PQ | Tuned model PQ |',
           '|---|---:|---:|---:|---:|']
    for scope in scopes:
        s=summary[scope]
        lines.append(f'| {scope} | {s["files"]} | {s["random_drawing_expected_counts_pooled"]["pq"]:.6f} | '
                     f'{s["best_existing_drawing_oracle"]["pq"]:.6f} | {s["tuned_model_reference"]["pq"]:.6f} |')
    lines += ['',json.dumps(summary['method'],indent=2)]
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
