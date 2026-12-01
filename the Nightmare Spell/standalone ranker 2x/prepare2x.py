"""Prepare compact ranker records from fresh frozen expert predictions."""
from ranker2x import (CACHE, MANIFEST, OUT, SOURCE, cache_paths, encode_candidate,
                      expert_candidates, identity, load_record, read_json,
                      verify_dependencies, write_json)
import gzip
import json
import numpy as np
import torch
import argparse
import time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import cv2
from pipeline import data
from pipeline.evaluate import ground_truth
from MOAB.filament_candidates import match_targets,predict_members
from MOAB.routing_backend import load_router
from MOAB.segmenters import load_models

TRUTH=None


def initialize():
    global TRUTH
    torch.set_num_threads(1);cv2.setNumThreads(1)
    manifest=read_json(MANIFEST)
    names=manifest['fitting_files']+manifest['checkpoint_files']+manifest['calibration_files']
    TRUTH=ground_truth(data.load_coco(),names)


def prepare_one(task):
    name,image,maps=task
    manifest=read_json(MANIFEST)
    candidates,features=expert_candidates(image,maps,manifest)
    targets=match_targets(candidates,TRUTH[name]) if name in TRUTH else np.empty((0,2),np.float32)
    assert np.isfinite(features).all() and np.isfinite(targets).all()
    array_path,mask_path=cache_paths(name)
    with array_path.with_suffix('.tmp').open('wb') as handle:
        np.savez_compressed(handle,features=features,targets=targets)
    array_path.with_suffix('.tmp').replace(array_path)
    temporary=mask_path.with_suffix('.tmp')
    with gzip.open(temporary,'wt',encoding='utf-8') as handle:
        json.dump([encode_candidate(c) for c in candidates],handle,allow_nan=False)
    temporary.replace(mask_path)
    return dict(filename=name,candidates=len(candidates),origin='fresh_streamed_inference',
                image_identity=identity(name),features=85,targets_fitted=name in TRUTH)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--manifest-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark=False
    verify_dependencies()
    manifest=read_json(MANIFEST)
    if args.manifest_only:
        print('Manifest ready: 500 fitting / 50 checkpoint / 51 calibration / 106 validation.',flush=True);return
    files=manifest['fitting_files']+manifest['checkpoint_files']+manifest['calibration_files']+manifest['validation_files']
    if args.limit:
        files=files[:args.limit]
    CACHE.mkdir(parents=True, exist_ok=True)
    missing=[];complete=[]
    for name in files:
        a,b=cache_paths(name)
        if a.exists() and b.exists():
            load_record(name);complete.append(name)
        else:
            missing.append(name)
    ledger_path=OUT/'preparation_records.json'
    ledger=read_json(ledger_path) if ledger_path.exists() else {}
    start=time.monotonic();done=len(complete)
    def record(result):
        nonlocal done
        done+=1;ledger[result['filename']]=result
        write_json(ledger_path,ledger)
        write_json(OUT/'progress.json',dict(stage='preparation',completed=done,total=len(files),
            filename=result['filename'],elapsed_seconds=time.monotonic()-start))
        print(f'Prepare {done}/{len(files)} {result["filename"]}: {result["candidates"]} candidates ({result["origin"]}); {(time.monotonic()-start)/60:.1f} min',flush=True)
    print(f'Preparation: {len(complete)} complete, {len(missing)} fresh inference.',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as executor:
        if missing:
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            router,cutoff=load_router(SOURCE,device)
            models=load_models(SOURCE,device)
            for model in models:
                model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
            pending=set()
            for name in missing:
                image=data.load_gray(data.TRAIN_IMAGES/name)
                maps=predict_members(image,router,cutoff,models,device,6)
                pending.add(executor.submit(prepare_one,(name,image,maps)))
                if len(pending)>=args.workers+1:
                    finished,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for future in finished:
                        record(future.result())
            while pending:
                finished,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in finished:
                    record(future.result())
    assert done==len(files)
    print(f'Preparation complete: {done} frames, {(time.monotonic()-start)/60:.1f} min.',flush=True)


if __name__=='__main__':
    main()
