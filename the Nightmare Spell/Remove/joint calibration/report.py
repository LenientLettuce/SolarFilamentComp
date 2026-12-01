"""Evaluate the frozen calibration winner, then publish matched-cohort comparisons."""
from runtime import *
import csv
import html
from collections import Counter
from MOAB.storage import write_json
from MOAB.routing_backend import sha256
from MOAB.validation_report import compact, size_metrics, save_csv
from MOAB.ensemble import evaluate_pixels
from MOAB.filament_ranker import controls
from pipeline.evaluate import ground_truth, score, METRIC
from pipeline import data
from train import candidates_for
from report_combined import walkthrough


def encode(predictions):
    return {n:[dict(size=m['size'],counts=m['counts'].decode('ascii')) for m in masks]
            for n,masks in predictions.items()}


def decode(path):
    return {n:[dict(size=m['size'],counts=m['counts'].encode('ascii')) for m in masks]
            for n,masks in read_json(path).items()}


def bootstrap(rows, seed=20261121):
    a=np.array([[r['new_iou_sum'],r['new_tp']+.5*(r['new_fp']+r['new_fn']),
                 r['old_iou_sum'],r['old_tp']+.5*(r['old_fp']+r['old_fn'])] for r in rows])
    rng=np.random.default_rng(seed)
    totals=a[rng.integers(0,len(a),size=(5000,len(a)))].sum(1)
    delta=np.divide(totals[:,0],totals[:,1],out=np.zeros(5000),where=totals[:,1]>0)-np.divide(
        totals[:,2],totals[:,3],out=np.zeros(5000),where=totals[:,3]>0)
    return dict(replicates=5000,unit='image, preserving all annotators together',
                delta_pq_95_percentile_interval=np.quantile(delta,[.025,.975]).tolist())


def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    selection=read_json(OUT/'selection.json')
    for path,expected in selection['dependencies'].items():
        assert sha256(path)==expected,f'Frozen dependency changed: {path}'
    manifest=read_json(OUT/'manifest.json')
    calibration,evaluation=manifest['calibration_files'],manifest['evaluation_files']
    assert set(calibration).isdisjoint(evaluation)
    files=calibration+evaluation
    config=selection['config'];priors,model=Priors(),CombinedRanker()
    # Access evaluation truth only after selection.json has been frozen.
    truth=ground_truth(data.load_coco(),files)
    out=OUT/'report';out.mkdir(exist_ok=True)
    predictions=dict(calibrated_combined={},inherited_combined=decode(BETTER/'combined/report/combined_predictions.json'),
        better_ranker=decode(BETTER/'report/better_ranker_predictions.json'),
        better_pixel_gate=decode(BETTER/'report/better_pixel_gate_predictions.json'),
        original_ranker=decode(SOURCE/'report/mixed_predictions.json'),base={},small={},large={})
    selected_sources={};per_image=[]
    post=read_json(SOURCE/'postprocess.json')['winner']
    for i,name in enumerate(files,1):
        legacy=candidates_for(name)
        control=controls({name:legacy},post)
        for source in MEMBERS:
            predictions[source][name]=control[source][name]
        with np.load(BETTER/'cache'/f'{identity(name)}.npz') as saved:
            image,maps=saved['image'],saved['maps']
        probability=np.load(BETTER/'cache'/f'{identity(name)}.gate.npy')
        candidates,features=pool(image,maps,probability,config,priors)
        selected=frame(model,candidates,features,config).select(config['cutoff'],config['edit_margin'])
        predictions['calibrated_combined'][name]=[m for m,_ in selected]
        selected_sources[name]=[SOURCES[c.primary] for _,c in selected]
        for label,values in predictions.items():
            one={name:values[name]};gt={name:truth[name]}
            result=score(one,gt)
            per_image.append(dict(model=label,filename=name,cohort='calibration' if name in calibration else 'evaluation',
                                  **compact(result),iou_sum=sum(result['matched_ious']),pixel_iou=evaluate_pixels(one,gt)['iou']))
        if i%5==0 or i==len(files):
            print(f'Frozen report inference {i}/{len(files)}',flush=True)
            write_json(OUT/'progress.json',dict(stage='frozen_report',completed=i,total=len(files)))
    metrics={}
    for cohort,names in (('calibration',calibration),('evaluation',evaluation),('all_development',files)):
        gt={n:truth[n] for n in names}
        metrics[cohort]={label:dict(instances=compact(score({n:values[n] for n in names},gt)),
                                  pixels=evaluate_pixels({n:values[n] for n in names},gt))
                         for label,values in predictions.items()}
    # Reproduce the calibration objective without the search's sufficient-statistic pooling.
    assert abs(metrics['calibration']['calibrated_combined']['instances']['pq']-selection['calibration']['pq'])<1e-10
    previous=read_json(BETTER/'combined/report/validation_report.json')['models']
    for label in predictions:
        if label=='calibrated_combined':
            continue
        key='combined_gate_then_ranker' if label=='inherited_combined' else label
        a,b=metrics['all_development'][label]['instances'],previous[key]['instances']
        assert abs(a['pq']-b['pq'])<1e-10,f'Historical baseline not reproduced: {label}'
        assert all(a[k]==b[k] for k in ('tp','fp','fn')),label
    bands={label:size_metrics({n:predictions[label][n] for n in evaluation},{n:truth[n] for n in evaluation})
           for label in ('inherited_combined','calibrated_combined','better_ranker','better_pixel_gate')}
    for label,values in bands.items():
        for key in ('tp','fp','fn'):
            assert sum(v[key] for v in values.values())==metrics['evaluation'][label]['instances'][key]
    paired=[]
    for name in evaluation:
        a=next(r for r in per_image if r['filename']==name and r['model']=='calibrated_combined')
        b=next(r for r in per_image if r['filename']==name and r['model']=='inherited_combined')
        paired.append(dict(filename=name,**{f'new_{k}':a[k] for k in ('tp','fp','fn','iou_sum')},
                         **{f'old_{k}':b[k] for k in ('tp','fp','fn','iou_sum')}))
    before=metrics['evaluation']['inherited_combined']['instances']
    after=metrics['evaluation']['calibrated_combined']['instances']
    trace=read_json(OUT/'search_trace.json')
    report=dict(metric=METRIC,calibration_images=len(calibration),evaluation_images=len(evaluation),
        config=config,inherited_config=inherited(),metrics=metrics,size_bands=bands,
        comparisons=dict(inherited_combined=dict(delta={k:after[k]-before[k] for k in ('pq','sq','precision','recall','tp','fp','fn')},
                                                  bootstrap=bootstrap(paired))),
        selected_sources={cohort:dict(Counter(s for n in names for s in selected_sources[n]))
                          for cohort,names in (('calibration',calibration),('evaluation',evaluation))},
        provenance=dict(manifest=manifest,selection_sha256=sha256(OUT/'selection.json'),report_code_sha256=sha256(__file__)),
        weights_updated=False,search_trace=trace,
        search_counts=dict(postprocessing_configurations=len(list((OUT/'search').glob('*.json'))),
                           selector_configurations=len(read_json(OUT/'selector_search.json')['rows'])),
        caveat=manifest['caveat'],search_limit=selection['search'])
    write_json(out/'validation_report.json',report)
    write_json(out/'combined_predictions.json',encode(predictions['calibrated_combined']))
    write_json(out/'selected_sources.json',selected_sources)
    save_csv(out/'per_image_scores.csv',per_image)
    save_csv(out/'size_band_scores.csv',[dict(model=label,band=band,**row) for label,values in bands.items() for band,row in values.items()])
    save_csv(out/'paired_evaluation.csv',paired)
    render_summary(report,out)
    # Nine examples are chosen only for display after all settings and scores are fixed.
    rows=[r for r in per_image if r['cohort']=='evaluation' and r['model']=='calibrated_combined']
    rows.sort(key=lambda r:(-r['pq'],r['filename']))
    high,low=rows[:3],list(reversed(rows[-3:]))
    used={r['filename'] for r in high+low};mean=np.mean([r['pq'] for r in rows])
    average=sorted((r for r in rows if r['filename'] not in used),key=lambda r:abs(r['pq']-mean))[:3]
    examples=[]
    for group,values in (('highest',high),('average',average),('worst',low)):
        for row in values:
            name=row['filename']
            with np.load(BETTER/'cache'/f'{identity(name)}.npz') as saved:
                image,maps=saved['image'],saved['maps']
            probability=np.load(BETTER/'cache'/f'{identity(name)}.gate.npy')
            candidates,features=pool(image,maps,probability,config,priors)
            selected=frame(model,candidates,features,config).select(config['cutoff'],config['edit_margin'])
            assert [m['counts'] for m,_ in selected]==[m['counts'] for m in predictions['calibrated_combined'][name]]
            row=dict(row,group=group)
            path=walkthrough(row,image,maps,probability,candidates,selected,truth[name],
                             dict(gate_threshold=config['gate']['threshold'],cutoff=config['cutoff'],edit_margin=config['edit_margin']),out)
            examples.append(dict(filename=name,group=group,pq=row['pq'],image=path.name))
            print(f'Rendered {group}: {name}',flush=True)
    report['examples']=examples
    write_json(out/'validation_report.json',report)
    write_reports(report,out)
    print(f'EVALUATION PQ {before["pq"]:.6f} -> {after["pq"]:.6f}; delta {after["pq"]-before["pq"]:+.6f}',flush=True)


def render_summary(report,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
    names=['base','small','large','original_ranker','better_ranker','better_pixel_gate','inherited_combined','calibrated_combined']
    for ax,cohort,title in zip(axes,('calibration','evaluation'),('53 calibration images (used for tuning)','53 evaluation images (excluded from this search)')):
        values=[report['metrics'][cohort][n]['instances']['pq'] for n in names]
        bars=ax.barh([n.replace('_',' ') for n in names],values,color=['#94a3b8']*3+['#f59e0b','#2563eb','#22c55e','#a78bfa','#7c3aed'])
        ax.bar_label(bars,fmt='%.4f',padding=3);ax.set_xlim(0,max(values)*1.16)
        ax.set_xlabel('Organizer pooled full-image PQ');ax.set_title(title)
    fig.savefig(out/'pq_summary.png',dpi=160);plt.close(fig)


def write_reports(report,out):
    metrics=report['metrics']['evaluation'];config=report['config']
    before=metrics['inherited_combined']['instances'];after=metrics['calibrated_combined']['instances']
    best_name=max(metrics,key=lambda name:metrics[name]['instances']['pq'])
    best_pq=metrics[best_name]['instances']['pq']
    lines=['# Nightmare Spell: joint expert and combined-pipeline calibration','',
        f"**53-image evaluation PQ: {before['pq']:.6f} → {after['pq']:.6f} ({after['pq']-before['pq']:+.6f}).**",'',
        f"The highest evaluation PQ among the compared paths is **{best_name}: {best_pq:.6f}**. "
        f"The calibrated combined path scores **{after['pq']:.6f}**. The active combined configuration was chosen on calibration alone; "
        'these evaluation results do not trigger another model or threshold selection.','',
        'The balanced ridge/native router feeds the three trained experts with three-view TTA and Hann blending. '
        'The trained spatial gate and the expert candidates enter the existing five-member joint ranker. '
        'One final selection suppresses duplicates and resolves shared pixels.','',
        '## Data and fitting policy','',
        'The 106 former validation filenames were shuffled with seed 20261120, then divided into **53 calibration and 53 evaluation images**. '
        'All annotator drawings of a filename stay together. Expert thresholds, source minimum areas, bridge low thresholds, maximum gaps, '
        'bridge radii, gate component settings, final cutoff, edit margin and prior blend were selected on the calibration half only. '
        'The winner was saved and hashed before evaluation scoring began.','',
        '**This run calibrates inference parameters; it does not update neural network weights.** Existing expert, gate, verifier and ranker training is retained. '
        'The earlier combiner training used 160 fitting, 32 checkpoint-holdout and 48 calibration images, all separate from these 106 filenames.','',
        report['caveat'],'',
        'The organizer metric counts every prediction/GT IoU > 0.5 pair and pools counts and matched IoUs over all nonempty drawings; masks are native 2048 × 2048. '
        'All rows below are rescored on the same 53 evaluation images.','',
        '![Matched-cohort PQ](pq_summary.png)','',
        '## Evaluation comparison','',
        '| Pipeline | PQ | SQ | Pixel IoU | TP | FP | FN |','|---|---:|---:|---:|---:|---:|---:|']
    for name,values in metrics.items():
        m=values['instances']
        lines.append(f"| {name} | {m['pq']:.6f} | {m['sq']:.6f} | {values['pixels']['iou']:.6f} | {m['tp']} | {m['fp']} | {m['fn']} |")
    ci=report['comparisons']['inherited_combined']['bootstrap']['delta_pq_95_percentile_interval']
    lines+=['',f'Paired image-bootstrap 95% percentile interval for the PQ change: [{ci[0]:+.6f}, {ci[1]:+.6f}] (5,000 resamples). '
             'This reflects sampling variability within the development set; it does not correct for earlier exposure to these images. '
             +('The interval includes zero, so this sample does not establish a reliable population improvement.' if ci[0]<=0<=ci[1] else ''),'',
             '## Selected settings','',
             '| Source | Threshold | Minimum area | Bridge enabled | Low threshold | Maximum gap | Radius |','|---|---:|---:|---|---:|---:|---:|']
    for source in SOURCES:
        c=config['gate'] if source=='gate' else config['experts'][source];b=c['bridge']
        lines.append(f"| {source} | {c['threshold']:.4f} | {c['min_area']} | {b['enabled']} | {b['low_threshold']:.4f} | {b['max_gap']} | {b['bridge_radius']} |")
    lines+=['',f"Final rank cutoff **{config['cutoff']:.4f}**, edit margin **{config['edit_margin']}**, prior blend **{config['prior_blend']:.3f}**.",
        'Bridge seed minimum area remains 100 pixels and local path-box margin remains 20 pixels. '
        'The source minimum area is applied both when proposing candidates and after overlap resolution.','',
        'The inherited expert thresholds were all 0.35, candidate minimum area was 100, and bridges used low threshold 0.30, gap 12 and radius 2. '
        'The original standalone expert report additionally applied a 475-pixel output minimum; those baseline rows retain that original policy.','',
        '## Calibration search','',
        report['search_limit'],'',
        f"Evaluated {report['search_counts']['postprocessing_configurations']} distinct complete-pipeline postprocessing configurations and "
        f"{report['search_counts']['selector_configurations']} final selector configurations on the 53 calibration files.",'',
        '| Stage | Calibration PQ |','|---|---:|']
    for stage in report['search_trace']:
        lines.append(f"| {stage['stage']} | {stage['winner']['pq']:.6f} |")
    lines+=['','## Cohorts must remain distinct','','| Cohort | Inherited combined PQ | Calibrated combined PQ |','|---|---:|---:|']
    for cohort in ('calibration','evaluation','all_development'):
        values=report['metrics'][cohort]
        lines.append(f"| {cohort} | {values['inherited_combined']['instances']['pq']:.6f} | {values['calibrated_combined']['instances']['pq']:.6f} |")
    lines+=['','The all-development row includes the tuning half and must not be presented as held-out performance. '
        'Neither the best displayed baseline nor the nine illustrated examples change the calibration-selected configuration.','',
        '## Evaluation by annotated native area','','| Area | Calibrated PQ | Inherited PQ | TP | FP | FN |','|---|---:|---:|---:|---:|---:|']
    for band,m in report['size_bands']['calibrated_combined'].items():
        old=report['size_bands']['inherited_combined'][band]
        lines.append(f"| {band} | {m['pq']:.6f} | {old['pq']:.6f} | {m['tp']} | {m['fp']} | {m['fn']} |")
    lines+=['','## Reproducibility and artifacts','',
        'Run `calibrate.py`, then `report.py` from this directory using the repository Python environment. '
        'The calibration manifest records exact filenames, image seed, annotation hash, source code and checkpoint hashes. '
        'Existing expert and gate maps are reused with their original image-identity keys. '
        'Runtime parity tests reproduce inherited masks and all 98 features exactly; source minimum-area and bridge-disable tests cover the new behavior. '
        'Report generation checks every historical 106-image baseline against its prior report, the calibration objective, '
        'area-band totals and exact RLE replay for every illustrated image.','',
        'See `validation_report.json`, `per_image_scores.csv`, `size_band_scores.csv`, `paired_evaluation.csv`, '
        '`combined_predictions.json`, `selected_sources.json`, `../selection.json` and `../search_trace.json`. '
        'This run adds only compact search results and final report artifacts; it reuses native maps without duplicating them.','',
        '## Nine evaluation walkthroughs','']
    for row in report['examples']:
        lines += [f"### {row['group'].title()}: {row['filename']} — PQ {row['pq']:.6f}",'',f"![Pipeline walkthrough]({row['image']})",'']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    cards=''.join(f'<h2>{html.escape(r["group"])} — {html.escape(r["filename"])}, PQ {r["pq"]:.4f}</h2><img src="{html.escape(r["image"])}">' for r in report['examples'])
    (out/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Nightmare Spell joint calibration</title><style>body{background:#111827;color:#eee;font:16px system-ui;margin:32px}img{max-width:100%}a{color:#a78bfa}</style><h1>Nightmare Spell joint calibration</h1><p>53 calibration / 53 evaluation files. Previously observed development data; frozen model weights.</p><p><a href="REPORT.md">Full report and settings</a></p><img src="pq_summary.png">'+cards,encoding='utf-8')


if __name__=='__main__':
    main()
