"""Nightmare Spell with the balanced native router and standalone 2x ranker.

Example from the repository root:
  .venv/Scripts/python.exe "the Nightmare Spell/inference.py" --image IMAGE --output predictions.json
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from MOAB.storage import read_json, write_json
from pipeline.data import load_gray


class NightmarePredictor:
    def __init__(self, device=None, *, use_appearance_normalization=True):
        config = read_json(HERE / 'active_inference.json')
        sys.path.insert(0, str(HERE / 'standalone ranker 2x'))
        from spine_nightmare import SpineNightmare

        self.run_dir = HERE / config['ranker_run']
        self.standalone = SpineNightmare(
            HERE / config["spine_models"], device, HERE / config["spine_ranker"],
            expert_overrides=config.get("spine_expert_overrides"),
            appearance_normalization=(config.get("spine_appearance_normalization")
                                      if use_appearance_normalization else None),
        )
        self.device = self.standalone.device
        self.routing_policy = config['routing_policy']
        self.mixed_model = config['pipeline']

    def predict(self, image):
        return self.standalone.predict(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    predictor = NightmarePredictor()
    masks = predictor.predict(load_gray(args.image))
    write_json(args.output, dict(image=str(args.image.resolve()), routing_policy=predictor.routing_policy,
                                mixed_model=predictor.mixed_model,
                                instances=[dict(size=m['size'], counts=m['counts'].decode('ascii')) for m in masks]))
    print(f'Wrote {len(masks)} filament instances to {args.output}')


if __name__ == '__main__':
    main()
