"""Sequential subprocesses isolate allocator/compiler state; never share GPU runs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from variants import CONFIGS

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--compiled',action='store_true')
    p.add_argument('--variants',nargs='+',default=[n for n,c in CONFIGS.items() if c[2]!='native_bn']);args=p.parse_args()
    logs=HERE/'logs';logs.mkdir(exist_ok=True)
    statuses=[]
    for variant in args.variants:
        suffix=variant+('_compiled' if args.compiled else '_eager')
        cmd=[sys.executable,str(HERE/'benchmark.py'),'--variant',variant]
        if args.compiled:cmd+=['--compile']
        elif variant in ('reference20','project_first20','combined20_12'):cmd+=['--profile']
        print('START',suffix,flush=True)
        try:
            with (logs/(suffix+'.log')).open('w',encoding='utf-8') as log:
                run=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=HERE.parent,timeout=600)
            status=dict(run=suffix,exit_code=run.returncode)
        except subprocess.TimeoutExpired:
            status=dict(run=suffix,error='600 second timeout')
        statuses.append(status);print(json.dumps(status),flush=True)
        (logs/('compiled_status.json' if args.compiled else 'eager_status.json')).write_text(json.dumps(statuses,indent=2))


if __name__=='__main__':main()
