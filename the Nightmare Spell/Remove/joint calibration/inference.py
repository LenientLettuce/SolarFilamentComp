"""Inference with the calibration-frozen Nightmare Spell combined pipeline."""
from runtime import CalibratedPredictor, OUT, SOURCES
from pathlib import Path
import argparse
from pipeline.data import load_gray
from MOAB.storage import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,default=OUT)
    parser.add_argument('--device',default=None)
    args=parser.parse_args()
    predictor=CalibratedPredictor(args.run_dir,args.device)
    masks,sources=predictor.predict_details(load_gray(args.image))
    write_json(args.output,dict(model='calibrated_gate_then_joint_ranker',image=str(args.image.resolve()),
        config=predictor.config,sources=sources,
        instances=[dict(size=m['size'],counts=m['counts'].decode('ascii')) for m in masks]))
    print(f'Wrote {len(masks)} instances to {args.output}',flush=True)


if __name__=='__main__':
    main()
