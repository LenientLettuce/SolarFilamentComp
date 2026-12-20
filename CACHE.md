# Rebuilding local caches and outputs

Run these commands from the repository root with the Python environment active. Install dependencies with `python -m pip install -r reqs.txt`. Keep the original datasets and frozen weights in the locations in the [Nightmare Spell README](the%20Nightmare%20Spell/README.md). The commands create the output directories as needed.

## Training tiles in `cache/`

```powershell
python build_cache.py
```

This builds the SQLite tile cache from the MAGFiLO training JPEGs and annotations. It uses `splits/split_by_file.json`, 256 px tiles, and the `ratio2` annotation policy. Pass `--dataset-root` or `--cache-dir` to use a different location. Training runs that use shared BCE targets build their additional target cache on demand.

## Predictions and scores in `runs/` or `results/`

```powershell
python "the Nightmare Spell/inference.py" --image "path/to/frame.jpeg" --output predictions.json
python "the Nightmare Spell/evaluate_magfilo_test.py" --limit 1 --output-dir runs/magfilo-smoke
python "the Nightmare Spell/evaluate_magfilo_test.py" --output-dir runs/magfilo-active
```

The full MAGFiLO evaluation requires CUDA, the 180 test JPEGs, and `magfilo_2024_v1.0.json` from [Harvard Dataverse](https://doi.org/10.7910/DVN/J6JNVK), placed under `MAGFiLO_1.0_Kaggle_2026/test/annotations_dataverse/`. Each run writes its own `predictions/`, `provenance.json`, and `metrics.json`. Repeat the same command to reuse completed per-image predictions. Use `--output-dir results/magfilo-active` if you prefer that output location. The old `SPINE Nightmare/test_dataverse/` prediction, smoke, and appearance-normalization folders do not need to be created.

### Competition CSV from the full Nightmare predictions

After the full MAGFiLO run above, convert its cached instances to `submission.csv` with the existing CSV writer and validator:

```powershell
@'
import json
from pathlib import Path

from pipeline.data import TEST_IMAGES, list_images
from pipeline.submission import validate_submission, write_submission

images = list_images(TEST_IMAGES)
if len(images) != 180:
    raise ValueError("Expected the complete set of 180 MAGFiLO test images.")

cache = Path("runs/magfilo-active/predictions")
predictions = {}
for image in images:
    instances = json.loads((cache / f"{image.stem}.json").read_text(encoding="utf-8"))
    predictions[image.stem] = [instance["counts"] for instance in instances]

write_submission(predictions, "submission.csv")
print(validate_submission("submission.csv", predictions))
'@ | python -
```

## Manuscript evaluation caches in `the Nightmare Spell/sub cross data eval/runtime/`

Place the SWEFil release as described in the [manuscript evaluation instructions](the%20Nightmare%20Spell/sub%20cross%20data%20eval/README.md). Run the full MAGFiLO evaluation above at least once to create `test_annotations.json` for voting.

```powershell
python "the Nightmare Spell/sub cross data eval/evaluate.py" --run full --model nightmare
python "the Nightmare Spell/sub cross data eval/stage_ablation.py"
python "the Nightmare Spell/sub cross data eval/nightmare_consensus_pilot.py" --full
```

The transfer command recreates the reference histogram and SWEFil predictions. The stage ablation reuses those predictions. The voting command builds its own per-image view cache. For the optional YOLO26x comparison, follow the upstream checkout instructions and install Ultralytics 8.4.214 in the Python environment. If its dependencies are already installed in that environment, you can put just the package in the ignored `vendor/` directory:

```powershell
python -m pip install --no-deps --target "the Nightmare Spell/sub cross data eval/vendor" ultralytics==8.4.214
python "the Nightmare Spell/sub cross data eval/evaluate.py" --run full --model both
```

For recorded manuscript results and the score-only bootstrap script, see the [paper evaluation bundle](the%20Nightmare%20Spell/Image%20and%20Vision%20Computing/evaluation_data.zip).
