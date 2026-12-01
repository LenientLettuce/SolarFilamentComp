"""Run learning or compiled comparisons sequentially with bounded per-run time."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['compiled','learn','frames'])
    p.add_argument('variants',nargs='+');args=p.parse_args()
    logs=HERE/'logs';logs.mkdir(exist_ok=True);statuses=[]
    for name in args.variants:
        env=os.environ.copy()
        env['TORCHINDUCTOR_CACHE_DIR']=str(HERE/'compiler_cache')
        env['TRITON_CACHE_DIR']=str(HERE/'triton_cache')
        if args.stage=='compiled':
            cmd=[sys.executable,str(HERE/'benchmark.py'),'--variant',name,'--compile']
        elif args.stage=='learn':
            cmd=[sys.executable,str(HERE/'train_probe.py'),'--variant',name,'--epochs','3','--batch','8']
        else:
            cmd=[sys.executable,str(HERE/'full_frame_eval.py'),'--variant',name]
        print('START',args.stage,name,flush=True)
        try:
            with (logs/(name+'.'+args.stage+'.log')).open('w',encoding='utf-8') as log:
                r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=HERE.parent,timeout=1200,env=env)
            status=dict(variant=name,exit_code=r.returncode)
        except subprocess.TimeoutExpired:status=dict(variant=name,error='1200 second timeout')
        statuses.append(status);print(json.dumps(status),flush=True)
        (logs/(args.stage+'_status.json')).write_text(json.dumps(statuses,indent=2))


if __name__=='__main__':main()
