# Solar filament inference, round two

The second-round preset accepts masks down to **200 native pixels**. It uses the original `New_Best_Model/best_model.zip` checkpoint and a separate 1,922-parameter verifier trained to score the checkpoint's candidate masks.

## Inference

1. Run the seeded and adaptive crop schedule with the original three flip views and Hann blending. Form mask candidates at probability thresholds from 0.50 to 0.90. Include variants with probability-supported bridges and a two-pixel erosion or dilation.
2. Recenter native-scale crops on small or weak responses, then add up to 16 ridge crops outside existing central coverage. Run the same checkpoint at the original orientation and two quarter-turn orientations. The locked preset uses these crops as evidence for scoring the original candidates.
3. Score each candidate using its shape, local H-alpha contrast, foreground and surrounding probabilities, and agreement with the centered views. The verifier learns the expected contribution to matched IoU across existing annotator drawings. An auxiliary ranking loss asks it to score the better of two overlapping mask variants higher.
4. Apply a score floor of 0.17 below 800 predicted pixels and 0.13 at 800 pixels or above. Keep the higher-scoring candidate when masks share at least 40% of the smaller mask. The verifier emits scores and the checkpoint supplies the pixel masks.

Local-background discrimination and candidate verification follow ideas in the solar filament literature. The use of a separate mask-quality score is inspired by Mask Scoring R-CNN. [Qu et al.](https://digitalcommons.njit.edu/fac_pubs/19704/), [Qahwaji and Colak](https://doi.org/10.1002/ima.20053), [Huang et al.](https://arxiv.org/abs/1903.00241)

## Development results

The 47 development images were scored out of fold with five folds grouped by observation date. The sweep covered probability and shape variants, 200-, 300- and 400-pixel floors, alternate crop masks, verifier architectures, and scoring and overlap thresholds. Selection required fewer false positives than the 475-pixel baseline, higher PQ than both baselines, at least as many matches under 800 pixels as the first-round rescue, and at least three additional 200–399 pixel matches. Within 0.002 PQ of the best qualifying setting, selection favored fewer false positives.

| Development configuration | PQ | False positives | False negatives | 200–399 px matches | Under 800 px matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 475-pixel baseline | 0.36324 | 383 | 216 | 10 / 57 | 97 / 194 |
| First-round rescue | 0.36373 | 416 | 203 | 14 / 57 | 110 / 194 |
| 200-pixel cutoff alone | 0.34533 | 547 | 182 | 28 / 57 | 130 / 194 |
| Best eligible 300-pixel setting by PQ | 0.38767 | 323 | 207 | 19 / 57 | 114 / 194 |
| Best eligible 400-pixel setting by PQ | 0.37502 | 348 | 214 | 18 / 57 | 110 / 194 |
| **Locked 200-pixel setting** | **0.38852** | **308** | **212** | **21 / 57** | **112 / 194** |

The best 200-pixel setting by raw PQ reached 0.39046 with 264 false positives and 97 matches below 800 pixels. The locked setting gives up 0.00194 PQ on development to retain 15 more small matches. The best 200-pixel configuration that could emit masks from the extra views reached 0.38196 PQ. Refitting the verifier without centered-view features, at the locked operating thresholds, reached 0.38320 PQ with 319 false positives and 107 small matches.

## Locked confirmation results

| Configuration | PQ | False positives | False negatives | 200–399 px matches | 400–799 px matches | Under 800 px matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 475-pixel baseline | 0.34532 | 416 | 226 | 10 / 47 | 78 / 125 | 88 / 175 |
| First-round rescue | 0.34556 | 471 | 206 | 19 / 47 | 89 / 125 | 108 / 175 |
| 200-pixel cutoff alone | 0.32309 | 623 | 189 | 28 / 47 | 96 / 125 | 125 / 175 |
| **Locked 200-pixel setting** | **0.37370** | **337** | **218** | **18 / 47** | **81 / 125** | **100 / 175** |

PQ improved by 0.02814 over the first-round rescue, with a paired 95% bootstrap interval of **+0.00837 to +0.05169**. False positives fell by 134 (28.5%), with an interval of 90 to 179 fewer. Against the original baseline, the PQ gain was 0.02838 with an interval of +0.00891 to +0.05059. Resampling 27-day blocks as a sensitivity check also gave positive PQ intervals for both comparisons.

Compared with the first-round rescue, this setting had 18 matches versus 19 in the 200–399 pixel band and matched eight fewer annotations in the 400–799 pixel band. It had 12 more false negatives overall. Against the original 475-pixel baseline, the setting matched 12 more annotations under 800 pixels and had eight fewer false negatives. The false-negative change against either reference had an interval spanning zero.

The 48 frames produced 415 emitted masks, 33 of them below 400 pixels. The smallest emitted mask was 210 pixels. Seventeen predictions below 400 pixels matched at least one drawing, with a smallest matched prediction of 258 pixels. The confirmation run averaged 3.31 seconds per frame including mask selection, with an average of 45.6 baseline crops and 29.3 centered crops. The baseline model pass averaged 1.72 seconds. The local single-image CSV smoke test produced four valid rows.

[Full confirmation metrics](confirmation.json) · [Per-frame counts](confirmation_per_frame.json)

## Evaluation and split

The organizer metric pools every IoU match strictly above 0.5 across annotator drawings. Size-band recall uses ground-truth mask areas. Predicted areas are measured independently in native pixels.

The verifier used 47 development frames from the checkpoint's validation split. The final fit used all 47 after the date-grouped tuning. Confirmation uses the other 48 frames, and the preset was locked before scoring them for this round. These frames had already been used to assess earlier pipelines. The two cohorts and the checkpoint's 601 training images have disjoint observation dates and no cross-group byte-identical images. Eleven other checkpoint-validation images share dates with checkpoint training and were excluded. Evaluation used repository annotations and images. The competition test set and external solar images and labels were outside the experiment.

## Run

Use the repository environment from the root. Pass an explicit image directory to run on local validation or other images. The default directory is the competition test image directory.

```powershell
.\.venv\Scripts\python.exe -m inference_round2.predict --images runs/ridge_proposals/smoke_images --out runs/inference_round2/smoke.csv
```

The inference entry point checks the checkpoint and verifier SHA-256 values and validates the generated CSV. The supplied preset and verifier are ready to run. In a fresh experiment copy, `python -m inference_round2.tune --lock` recreates the preset, and `python -m inference_round2.confirm` runs the paired evaluation. Maps and tuning grids are cached under `runs/inference_round2`. These commands guard against replacing an existing locked preset or completed confirmation.
