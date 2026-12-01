# Solar filament inference, round four

The goal is at least 0.400 organizer PQ, higher recall and precision for 500–3,000 pixel filaments, and similar PQ outside that range. Round three reached 0.38949 on 48 confirmation frames. Its development audit found that 63 missed mid-size annotations already had a qualifying mask somewhere in the candidate bank.

## Experiments

- Joint mask selection and a verifier trained to choose the best mask within each overlap group offered limited gains. Their strongest PQ settings traded away mid-size recall.
- An appearance scorer takes a local H-alpha crop, a contrast plane, and a proposed binary mask. It emits three scalar quality estimates. Its pretraining used 16,088 examples on 240 original checkpoint training frames. Examples include perturbed local contours and candidate masks produced by the frozen checkpoint. The five-fold fine-tuning experiment used development frames only. The contour replacement pass uses the source-only scorer.
- Detector-centered rotated crops added qualifying masks for two more development annotations, taking the bank from 356 to 358 of 403. This experiment measured candidate coverage.
- Signed-distance contour fusion is the most useful shape change. It takes one competing contour per view near an existing detection, averages their local signed distances, and scores the zero contour against the existing mask. The selector rejects replacements that would conflict with another retained or refined mask.
- A separate rejection rule drops a mid-size mask when detector support and the original mask verifier score are both low. The output retains every round-three mask under 550 or above 3,000 predicted pixels. Qualifying replacement contours have 500 to 3,000 predicted pixels.

All segmentation probabilities come from `New_Best_Model/best_model.zip`. Model weights and artifact hashes are checked at inference. Training and tuning used local repository data only. The 47 development frames and 48 confirmation frames are disjoint by date and byte hash from the original checkpoint training split. The 48 frames were used to assess earlier rounds. The competition test set was outside the study.

## Development results

| Configuration | Overall PQ | Mid-size matches | Mid-size false positives | Under 500 PQ | Over 3,000 PQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round three, out of fold | 0.40298 | 290 / 403 | 199 | 0.27728 | 0.39104 |
| First contour-only comparison | 0.40756 | 294 / 403 | 195 | 0.27738 | 0.39104 |
| **Locked contour and rejection pass** | **0.41312** | **292 / 403** | **170** | **0.27291** | **0.38570** |

The first contour-only comparison measured the contour swaps before adding the final check between new replacement masks. The locked version applies that check and uses a tighter neighborhood for each averaged contour.

## Confirmation results

| Metric | Round two | Round three | Round four |
| --- | ---: | ---: | ---: |
| Overall PQ | 0.37370 | 0.38949 | **0.39577** |
| 500–3,000 PQ | 0.36055 | 0.38263 | **0.39303** |
| 500–3,000 recall | 64.16% | **65.61%** | 64.74% |
| Precision for predicted 500–3,000 px masks | 46.83% | 51.76% | **54.61%** |
| 500–3,000 false positives | 260 | 219 | **192** |
| Under 500 PQ | 0.30422 | **0.31510** | 0.31005 |
| Over 3,000 PQ | **0.47078** | 0.46803 | 0.46812 |

The locked preset improved overall PQ by 0.00627 over round three, with a paired 95% observation-day bootstrap interval of +0.00117 to +0.01169. It fell 0.00423 short of 0.400. It matched 224 of 346 mid-size annotations. That is two more than round two and three fewer than round three. The evaluator verified all 114 outside-band masks against round three.

After confirmation, a separate development-only study scored unused detector centers by aggregating the masks associated with each center. Its strongest result added one mid-size match and two false positives, taking development PQ from 0.41312 to 0.41330. It did not clear the joint precision and recall requirement against the locked round-four preset.

The locked submission CLI passed a local image smoke test. The targeted test run passed 28 tests.

[Full confirmation metrics](confirmation.json) · [Per-frame counts](confirmation_per_frame.json)

## Reproduce

Run these commands from the repository root with the pipeline environment active.

```powershell
python -m inference_round4.patches source
python -m inference_round4.appearance --pretrain
python -m inference_round4.fusion
python -m inference_round4.lock
```

The development banks are shared with round three. Round-four caches are under `runs/inference_round4`. The `--write` flag freezes a preset only if it clears 0.410 development PQ, improves both mid-size rates, and stays within a 0.010 PQ decline on either outside band. The paired confirmation command checks round-two and round-three counts against their saved per-frame results.

```powershell
python -m inference_round4.lock --write
python -m inference_round4.confirm
python -m inference_round4.predict --images runs/ridge_proposals/smoke_images --out runs/inference_round4/smoke.csv
```
