# Solar filament inference, round three

This experiment targets the 500–3,000 native-pixel band while retaining the round-two output outside that predicted size range. It uses the same frozen segmentation checkpoint and the organizer's strict IoU > 0.5 matching rule. The target is pooled PQ of at least 0.400, higher precision and recall in the target band, and a decline of at most 0.010 PQ in either outside band.

## What round two missed

On 47 development frames, round two matched 289 of 403 target-band annotations. Its native mask bank already contained a qualifying mask for 37 of the 114 misses. For another 62, the expanded round-two bank had a best IoU between 0.25 and 0.50. Wider crops, contrast-adjusted crops, and alternate contours expanded qualifying candidate coverage from 326 to 351 of 403. Coverage measures whether any candidate could match the annotation and does not measure output recall.

A second verifier scores candidate masks from local contrast, mask geometry, frozen-model probabilities across several views, and agreement with alternate candidates. Its transfer version uses 80 date-distinct files from checkpoint training before fitting on the development folds. The postprocessor can add a new detection, replace overlapping mid-size masks, or remove an unsupported mid-size prediction. Round-two predictions under 500 or over 3,000 predicted pixels are protected from edits.

A separate center-and-box detector uses the original 601 training frames and existing annotations. The longer run finished 84 epochs in 12 minutes and 27 seconds. Its top 20 centers fell within 26 native pixels of 358 of 403 mid-size annotated spine midpoints, up from 325 with the shorter run. It predicts one peak near the annotated spine midpoint and regresses the box size. The segmentation checkpoint supplies all masks. The wider detector can choose different crop extents based on the predicted dimensions and propose splits when separated centers land in one model component. Center-and-box prediction follows the approach of Zhou et al. Local fragment linking follows ideas from the solar filament literature. [Objects as Points](https://arxiv.org/abs/1904.07850), [Adaptive merging of broken filaments](https://oars.uos.ac.uk/287/), [Qu et al.](https://digitalcommons.njit.edu/fac_pubs/19704/)

## Development results

| Configuration | Overall PQ | 500–3,000 PQ | 500–3,000 matches | 500–3,000 false positives | Under 500 PQ | Over 3,000 PQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Round two, grouped out of fold | 0.38852 | 0.41466 | 289 / 403 | 234 | 0.28573 | 0.35787 |
| Transfer verifier and context views | 0.40073 | 0.43144 | 290 / 403 | 198 | 0.27897 | 0.37408 |
| Longer detector with verifier blend and size guard | 0.40298 | 0.43226 | 290 / 403 | 199 | 0.27728 | 0.39104 |

The shorter detector generated qualifying masks for the same 351 target annotations covered by the context views. The longer detector and split proposals reached 356. The longer detector also helped select existing masks. The locked candidate combines its mask verifier with the transfer verifier and uses detector confidence when scoring mid-size edits. It preserves original predicted masks below 550 pixels because a prediction slightly above 500 pixels can still match an annotation below 500.

## Locked confirmation results

| Metric | Round two | Round three |
| --- | ---: | ---: |
| Overall PQ | 0.37370 | **0.38949** |
| 500–3,000 PQ | 0.36055 | **0.38263** |
| 500–3,000 recall | 64.16% | **65.61%** |
| Precision for predicted 500–3,000 px masks | 46.83% | **51.76%** |
| 500–3,000 matches | 222 / 346 | **227 / 346** |
| 500–3,000 false positives | 260 | **219** |
| Under 500 PQ | 0.30422 | **0.31510** |
| Over 3,000 PQ | **0.47078** | 0.46803 |
| Overall false negatives | 218 | **212** |

Overall PQ improved by **0.01579**, with a paired 95% observation-day bootstrap interval of **+0.00824 to +0.02279**. The improvement in target-band PQ was 0.02208, with an interval of +0.01030 to +0.03306. Mid-size recall improved by five matches. Its interval spans zero. Matches increased from 134 to 143 for 1,000–3,000 pixel annotations and fell from 88 to 84 for 500–999 pixel annotations. The confirmation result fell short of 0.400.

The development residual audit found 113 missed annotations in the target band. For 33 of them, a qualifying mask was available and did not conflict with any emitted mask. For 30, a qualifying mask conflicted with an emitted mid-size mask. Three were blocked by the size guard. The other 47 lacked a qualifying mid-size mask. These counts come from the development folds and are available via `python -m inference_round3.diagnose`. A follow-up consensus gate added one mid-size match and two false positives on development, taking PQ to 0.40318. This gate was measured separately from the locked confirmation.

[Full confirmation metrics](confirmation.json) · [Per-frame counts](confirmation_per_frame.json)

## Split and measurement

- The proposal detector fits on the frozen checkpoint's original 601 training files. The separate mask verifier uses 47 development frames with five folds grouped by observation date. No verifier fold fits on its own validation dates. The transfer arm pretrains on an 80-frame subset of the original checkpoint training files.
- The 48 confirmation frames have disjoint dates and SHA-256 image content from fitting and development. They were used in prior rounds. A single preset is frozen on development metrics before scoring this round's confirmation. The competition test images remain outside the experiment.
- True matches and false negatives are attributed to the annotated area. False positives are attributed to predicted area. Size-band PQ uses those contributions, whose counts and matched IoU sums add up to the organizer's pooled result. A predicted mask can match a neighboring ground-truth size band, even when the experiment preserves all outside-band predicted masks.

## Reproduce development

Run from the repository root in the pipeline environment.

```powershell
python -m inference_round3.audit
python -m inference_round3.source
python -m inference_round3.advanced transfer
python -m inference_round3.detector
python -m inference_round3.detector --wide --epochs 84 --limit-minutes 15
python -m inference_round3.detector_audit
python -m inference_round3.detector_study --variant wide
python -m inference_round3.guided --variant wide
python -m inference_round3.guided --variant wide --guard
python -m inference_round3.lock
```

Development arrays and grids are cached in `runs/inference_round3`. The lock command lists qualifying options. Its `--write` flag freezes the best development option that clears 0.400 and the size-band criteria. `python -m inference_round3.confirm` scores that preset and checks the round-two reference against its original per-frame counts.


## Inference entry point

The locked preset and its small verifier and detector weights are in this directory. Run on an explicit local image folder as follows.

```powershell
.\.venv\Scripts\python.exe -m inference_round3.predict --images runs/ridge_proposals/smoke_images --out runs/inference_round3/smoke.csv
```

Use a fresh output filename for repeated runs. The entry point verifies the checkpoint and artifact hashes and validates the output CSV.
