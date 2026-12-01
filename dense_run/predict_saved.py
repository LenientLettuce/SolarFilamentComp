"""Run frozen inference on a local image with checkpoint metadata, no training.

Example, from repository root:
  .venv/Scripts/python.exe dense_run/predict_saved.py --image path/to/frame.jpeg --name frame
Outputs stay in dense_run/predictions/. The original notebook is not edited.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import evaluate_frozen as e
from frozen_postprocess import extract_instances

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--image',type=Path,required=True);parser.add_argument('--name',default='prediction');args=parser.parse_args()
    if Path(args.name).name!=args.name or args.name in ['.','..']:raise ValueError('--name must be a filename stem')
    frozen=json.loads((e.OUT/'frozen_choices.json').read_text());cfg=frozen['experiments'][frozen['selected']]
    sel=json.loads((e.OUT/'selected_selector.json').read_text())
    model=e.model();image=e.NS['load_gray'](args.image)
    probability,cost,events,_=e.infer(model,image,cfg['variant'],sel)
    labels,instances=extract_instances(probability,cfg['threshold'],cfg['min_area'],cfg['confidence'])
    out=e.OUT/'predictions';out.mkdir(exist_ok=True)
    np.savez_compressed(out/f'{args.name}.npz',probability=probability.astype('float32'),instances=labels)
    Image.fromarray((labels>0).astype('uint8')*255).save(out/f'{args.name}_mask.png')
    (out/f'{args.name}.json').write_text(json.dumps(dict(checkpoint_sha256=frozen['checkpoint_sha256'],settings=cfg,cost=cost,components=instances,refinement_windows=events),indent=2))
    print('Saved',out/f'{args.name}.npz')

if __name__=='__main__':main()
