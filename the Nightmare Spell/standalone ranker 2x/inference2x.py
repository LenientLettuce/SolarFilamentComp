"""Run the doubled standalone Nightmare Spell ranker on one image."""
from ranker2x import Predictor,OUT
from pathlib import Path
import argparse
from MOAB.storage import write_json
from pipeline.data import load_gray


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,default=OUT)
    parser.add_argument('--device',default=None)
    args=parser.parse_args()
    predictor=Predictor(args.run_dir,args.device)
    masks,sources=predictor.predict_details(load_gray(args.image))
    write_json(args.output,dict(model='standalone_ranker_2x',image=str(args.image.resolve()),
        config=predictor.config,sources=sources,
        instances=[dict(size=m['size'],counts=m['counts'].decode('ascii')) for m in masks]))
    print(f'Wrote {len(masks)} instances to {args.output}',flush=True)


if __name__=='__main__':
    main()
