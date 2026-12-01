"""Deterministic 53/53 development split and resumable combined-PQ search.

All search objectives use only the calibration half. The report stage is separate.
"""
from runtime import *
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import time
from MOAB.storage import write_json
from MOAB.routing_backend import sha256
from MOAB.validation_report import compact
from pipeline.evaluate import ground_truth, score, METRIC
from pipeline import data
from combined_model import verify_inputs, cache_pool

PRIORS = MODEL = TRUTH = None


def initialize():
    global PRIORS, MODEL, TRUTH
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    PRIORS, MODEL = Priors(), CombinedRanker()
    names = read_json(OUT/'manifest.json')['calibration_files']
    TRUTH = ground_truth(data.load_coco(), names)


def worker(task):
    name, configurations = task
    with np.load(BETTER/'cache'/f'{identity(name)}.npz') as saved:
        image, maps = saved['image'], saved['maps']
    probability = np.load(BETTER/'cache'/f'{identity(name)}.gate.npy')
    mask_cache = {}
    results = []
    for config in configurations:
        candidates, features = pool(image, maps, probability, config, PRIORS, mask_cache)
        selected = frame(MODEL, candidates, features, config).select(config['cutoff'], config['edit_margin'])
        results.append(compact(score({name:[m for m, _ in selected]}, {name:TRUTH[name]})))
    return results


def pooled(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ('tp','fp','fn'))
    # compact contains SQ; recover IoU sum exactly to floating precision.
    total = sum(r['sq']*r['tp'] for r in rows)
    denominator = tp+.5*(fp+fn)
    return dict(pq=total/denominator if denominator else 0., sq=total/tp if tp else 0., tp=tp, fp=fp, fn=fn)


def unique(configs):
    return list({signature(c):c for c in configs}.values())


def evaluate(executor, configs, label, files):
    configs = unique(configs)
    cache = OUT/'search'; cache.mkdir(exist_ok=True)
    results, pending = {}, []
    for cfg in configs:
        path = cache/f'{signature(cfg)}.json'
        if path.exists():
            record = read_json(path)
            assert record['config'] == cfg and record['files'] == files
            results[signature(cfg)] = record
        else:
            pending.append(cfg)
    if pending:
        start = time.monotonic()
        per_image = []
        for i, values in enumerate(executor.map(worker, [(n, pending) for n in files]), 1):
            per_image.append(values)
            if i%5 == 0 or i==len(files):
                print(f'{label}: {i}/{len(files)} calibration frames, {len(pending)} configurations; {time.monotonic()-start:.1f}s', flush=True)
                write_json(OUT/'progress.json', dict(stage=label, completed=i, total=len(files), configurations=len(pending)))
        for j, cfg in enumerate(pending):
            rows = [v[j] for v in per_image]
            record = dict(config=cfg, files=files, metrics=pooled(rows), per_image=rows)
            write_json(cache/f'{signature(cfg)}.json', record)
            results[signature(cfg)] = record
    # Stable incumbent-first ordering on ties.
    winner = max((results[signature(c)] for c in configs), key=lambda r:r['metrics']['pq'])
    print(f'{label} winner PQ {winner["metrics"]["pq"]:.6f}: {signature(winner["config"])}', flush=True)
    return winner, [dict(config=r['config'], metrics=r['metrics']) for r in results.values()]


def changed(config, source, **values):
    result = copy.deepcopy(config)
    target = result['gate'] if source == 'gate' else result['experts'][source]
    for key, value in values.items():
        if key in DEFAULT_BRIDGE:
            target['bridge'][key] = value
        else:
            target[key] = value
    if target['bridge']['enabled'] and target['bridge']['low_threshold'] >= target['threshold']:
        target['bridge']['low_threshold'] = round(target['threshold']-.05, 4)
    return result


def coarse(config, source):
    rows = [config]
    profiles = [(.325,100,.25,12,2),(.4,100,.3,12,2),(.45,175,.25,18,1),
                (.5,250,.3,12,1),(.6,100,.25,24,2),(.35,50,.3,12,2),
                (.35,250,.3,12,2),(.35,475,.3,12,2),(.35,100,.2,24,1),
                (.35,100,.25,18,3),(.275,100,.2,12,2)]
    for threshold, area, low, gap, radius in profiles:
        rows.append(changed(config,source,threshold=threshold,min_area=area,low_threshold=low,
                            max_gap=gap,bridge_radius=radius,enabled=True))
    rows.append(changed(config,source,enabled=False))
    return rows


def refine(config, source):
    c = config['gate'] if source == 'gate' else config['experts'][source]
    rows = [config]
    settings = dict(threshold=[round(c['threshold']+d,4) for d in (-.025,.025)],
                    min_area=[max(25,c['min_area']-75),c['min_area']+75],
                    low_threshold=[max(.05,round(c['bridge']['low_threshold']+d,4)) for d in (-.05,.05)],
                    max_gap=[max(1,c['bridge']['max_gap']-6),c['bridge']['max_gap']+6],
                    bridge_radius=[max(0,c['bridge']['bridge_radius']-1),c['bridge']['bridge_radius']+1])
    for key, values in settings.items():
        rows.extend(changed(config, source, **{key:v}) for v in values)
    rows.append(changed(config, source, enabled=not c['bridge']['enabled']))
    return rows


def selector_sweep(config, files):
    """Exactly score each prefix after full ranking/deconfliction, using cal files only."""
    output = OUT/'selector_search.json'
    if output.exists():
        saved = read_json(output)
        assert saved['input_config'] == config
        return saved['winner'], saved['rows']
    initialize()
    combos = list(product((0., .125, .25, .375, .5), (None,0.,.025,.05),
                          [round(float(v),4) for v in np.arange(.15,.551,.0125)]))
    totals = [[] for _ in combos]
    for i,name in enumerate(files,1):
        with np.load(BETTER/'cache'/f'{identity(name)}.npz') as saved:
            image,maps = saved['image'],saved['maps']
        probability = np.load(BETTER/'cache'/f'{identity(name)}.gate.npy')
        candidates, features = pool(image,maps,probability,config,PRIORS)
        trained, prior = scores(MODEL,candidates,features)
        for blend in (0., .125, .25, .375, .5):
            f = ConfiguredFrame(candidates,(1-blend)*trained+blend*prior,config)
            for margin in (None,0.,.025,.05):
                utilities = {id(c):float(u) for c,u in zip(candidates,f.utility)}
                selected = [(m,utilities[id(c)]) for m,c in f.select(.15,margin)]
                for index,(b,m,cutoff) in enumerate(combos):
                    if b==blend and m==margin:
                        pred = [mask for mask,u in selected if u>=cutoff]
                        totals[index].append(compact(score({name:pred},{name:TRUTH[name]})))
        if i%5==0 or i==len(files):
            print(f'Joint selector calibration {i}/{len(files)}',flush=True)
    rows = []
    for (blend,margin,cutoff), values in zip(combos,totals):
        c = copy.deepcopy(config); c.update(prior_blend=blend,edit_margin=margin,cutoff=cutoff)
        rows.append(dict(config=c,metrics=pooled(values)))
    incumbent = next((r for r in rows if signature(r['config'])==signature(config)),None)
    winner = max(([incumbent] if incumbent else [])+rows,key=lambda r:r['metrics']['pq'])
    write_json(output,dict(input_config=config,winner=winner,rows=rows))
    return winner,rows


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    torch.set_num_threads(1); cv2.setNumThreads(1)
    manifest, deps = verify_inputs()
    for p in (BETTER/'combined/combined_ranker.pth',Path(__file__),HERE/'runtime.py',data.ANNOTATION_PATH):
        deps[str(p)] = sha256(p)
    deps.update(manifest['dependencies'])
    files = sorted(manifest['validation_files'])
    order=np.random.default_rng(20261120).permutation(files).tolist()
    calibration, evaluation = sorted(order[:len(files)//2]), sorted(order[len(files)//2:])
    assert len(calibration)==len(evaluation)==53
    assert set(calibration).isdisjoint(evaluation)
    assert set(files).isdisjoint(manifest['training_files']+manifest['calibration_files'])
    provenance=dict(seed=20261120,calibration_files=calibration,evaluation_files=evaluation,
                    previous_training_files=manifest['training_files'], previous_calibration_files=manifest['calibration_files'],
                    dependencies=deps,metric=METRIC,weights_updated=False,
                    objective='pooled organizer PQ of complete gate + expert pool + joint ranker pipeline',
                    caveat='53 former validation files used for postprocessing calibration; remaining 53 not used in this search. All 106 were observed in previous development reports, so no fresh test claim.')
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.json').exists():
        assert read_json(OUT/'manifest.json')==provenance,'Inputs changed; use a fresh run directory.'
    else:
        write_json(OUT/'manifest.json',provenance)
    if (OUT/'selection.json').exists():
        print('Selection already frozen.',flush=True); return
    cfg=inherited(); trace=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as executor:
        baseline,rows=evaluate(executor,[cfg],'inherited baseline',calibration)
        trace.append(dict(stage='inherited',winner=baseline['metrics'],config=cfg))
        for source in SOURCES:
            best,rows=evaluate(executor,coarse(cfg,source),f'coarse {source}',calibration)
            cfg=best['config'];trace.append(dict(stage=f'coarse {source}',winner=best['metrics'],config=cfg,rows=rows))
            write_json(OUT/'search_trace.json',trace)
        for source in SOURCES:
            best,rows=evaluate(executor,refine(cfg,source),f'refine {source}',calibration)
            cfg=best['config'];trace.append(dict(stage=f'refine {source}',winner=best['metrics'],config=cfg,rows=rows))
            write_json(OUT/'search_trace.json',trace)
    winner,rows=selector_sweep(cfg,calibration)
    trace.append(dict(stage='joint selector',winner=winner['metrics'],config=winner['config'],settings_tried=len(rows)))
    write_json(OUT/'search_trace.json',trace)
    # This file is frozen before any evaluation-half truth is accessed by the reporting stage.
    write_json(OUT/'selection.json',dict(config=winner['config'],calibration=winner['metrics'],
                inherited_calibration=baseline['metrics'],chosen_on='53 calibration files only',
                dependencies=deps,search='One coarse and one local coordinate pass across four sources; joint selector grid. Finite search, not a global optimum.',
                weights_updated=False))
    print(f'FROZEN CALIBRATION PQ {baseline["metrics"]["pq"]:.6f} -> {winner["metrics"]["pq"]:.6f}',flush=True)


if __name__=='__main__':
    main()
