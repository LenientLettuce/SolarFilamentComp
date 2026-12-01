# Solar filament inference, round five

The comparison starts from the locked round-four preset. The target remains at least 0.400 organizer PQ with higher precision and recall than round two for 500–3,000 pixel filaments. The outside-band tolerance is a decline of at most 0.010 PQ. Every scored round-four mask below 500 or above 3,000 predicted pixels must be retained exactly.

## What was tested

The 47 development frames had 111 missed mid-size annotations in round four. In the frozen candidate bank, 38 had a qualifying mask that could be added without overlap, 23 had one that could replace a single output mask, three had a conflict with a protected mask, and 47 lacked a qualifying mask. The overlap audit uses the final round-four contours.

- Native-resolution 512-pixel views and directional gap bridges did not add qualifying annotations beyond the existing mid-size candidate bank. Additional boundary smoothing and probability-guided contours did not improve the development result on their own.
- Two small detector-peak scorers were fitted on 48,080 peaks from the original 601 training images. Their target is the fraction of annotation drawings that support a peak. A separate ridge calibration estimates frame reliability, using five date-grouped development folds for evaluation.
- A paired contour scorer was fitted on 19,878 pairs from 240 original training images. It compares both masks in a common image crop and predicts the change in matched IoU. All masks originate from the frozen checkpoint and its geometric postprocessing. The scorer emits scalar gains.
- The locked selector combines frame-adjusted rejection and rescue with conservative contour replacement. It leaves new rescues out of frames where it accepts a contour replacement, because the development cache did not include overlap matrices between those two candidate sets.

## Development results

| Configuration | Overall PQ | 500–3,000 matches | 500–3,000 false positives |
| --- | ---: | ---: | ---: |
| Round four, reconstructed from out-of-fold scores | 0.41312 | 292 / 403 | 170 |
| Best eligible frame calibration | 0.41469 | 293 / 403 | 168 |
| **Locked combination** | **0.41524** | **293 / 403** | **168** |

Round five reused the 48 confirmation images assessed in earlier rounds. They were excluded from fitting and selection for this round. No external solar imagery or labels were used. The competition test set was outside the experiment.

## Run

Run from the repository root with the pipeline environment active.

```powershell
python -m inference_round5.geometry
python -m inference_round5.boundaries
python -m inference_round5.agreement
python -m inference_round5.center_study
python -m inference_round5.frame_prior
python -m inference_round5.relative
python -m inference_round5.relative_study
python -m inference_round5.fragments
python -m inference_round5.combine
python -m inference_round5.lock --write
python -m inference_round5.confirm
```

The fitting and development caches are in `runs/inference_round5`. The locked preset includes a SHA-256 digest for the frozen segmentation checkpoint, the round-four preset, and each new scorer. Inference on a local smoke image can be reproduced with a fresh output path.

```powershell
python -m inference_round5.predict --images runs/ridge_proposals/smoke_images --out runs/inference_round5/smoke.csv
```
