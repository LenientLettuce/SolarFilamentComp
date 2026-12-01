# Solar filament inference with ridge proposals

This study uses `New_Best_Model/best_model.zip` as a frozen 256 × 256 segmenter. The experimental entry point is `inference_study.predict`. It loads a locked preset, verifies the checkpoint SHA-256, and writes and validates the standard competition CSV.

Run the balanced small-filament preset from the repository root with the pipeline environment active.

```powershell
python -m inference_study.predict --preset inference_study/balanced_preset.json --out runs/ridge_proposals/submission.csv
```

Use `--images <directory>` for a different input directory and `--checkpoint <path>` for another copy of the same weights.

## First inference experiment

1. Keep the original CLAHE grid and strong-seed crop selection. Rank additional centers on the solar disk by positive transverse curvature of dark ridges at Gaussian scales 1.5, 3 and 6 pixels. Penalize curvature along the ridge and normalize by the local response. Skip centers already inside the central 128 × 128 pixels of an existing crop.
2. Add up to 24 native 256 × 256 crops at the selected centers. These image-only proposals replace the baseline's probability-driven adaptive shifts. Run the original grayscale scaling, three-view flip averaging and Hann stitching.
3. Threshold at 0.70 and apply the tuned probability-supported bridge. Use the two principal axes of each mask to estimate elongation. Keep masks of at least 900 pixels. In the 475–899 pixel range, require an elongation of at least 2.2. In the 350–474 pixel range, additionally require mean model probability of at least 0.89.

Hao et al. describe solar filaments as elongated dark Hα features and use disk preprocessing and morphology for recognition. The multiscale Hessian response here adapts Frangi et al.'s use of local second-order structure for curvilinear features. Diercke et al. discuss the precision and recall tradeoff in Hα filament detection and provide another example of separating localization from segmentation. [Hao et al.](https://arxiv.org/abs/1303.6367), [Frangi et al.](https://research.manchester.ac.uk/en/publications/multiscale-vessel-enhancement-filtering/), [Diercke et al.](https://arxiv.org/abs/2402.15407)

## Evaluation protocol

- Used the existing MAGFiLO annotations and checkpoint validation split. The 47 tuning frames and 48 confirmation frames come from the repository's previous inference study. The split excludes 11 validation frames that share a date with checkpoint training. All drawings of an image stay together. Byte hashes found no duplicate images across checkpoint training, tuning and confirmation.
- The baseline is the previously tuned seeded + adaptive pipeline at 0.70, with a 475-pixel cutoff and a probability-supported bridge. It uses the same checkpoint, flip averaging and blending as the candidate. The same-gate control applies the candidate's output rules to the baseline probability map.
- Only the tuning frames were used to choose settings for this study. The confirmation frames had been used for earlier baseline comparisons. The new preset was locked before scoring its confirmation predictions. Competition test images and external imagery or labels were outside the study.
- PQ pools organizer matches with strict IoU > 0.5 across individual annotator drawings. Small-instance recall uses annotations below 800 native pixels. Crop coverage counts an annotation when at least 90% of its pixels fall inside the union of the crops.

## Tuning observations

The baseline covered 191 of 194 small annotations, and the 24-ridge crop plan covered 193. The central crop regions, excluding 32 pixels from each edge, covered 188 and 193 respectively. The baseline matched 97 small annotations. Removing its final area cutoff increased that to 130 and raised false positives from 383 to 695.

| Configuration | Tuning PQ | Small matches |
| --- | ---: | ---: |
| Tuned baseline | 0.36324 | 97 |
| Baseline crop plan, same output gate | 0.37302 | 101 |
| 24 ridge crops with the baseline output rules | 0.35909 | 100 |
| **24 ridge crops with the locked output gate** | **0.36965** | **104** |

Dense overlapping coverage reached all 194 small annotations, but its best tuned PQ was 0.35184. A separate high-magnification branch also added too many false positives. The selection rule required both higher PQ and more small matches than the tuned baseline, then ranked qualifying proposal configurations by PQ.

## First confirmation result

| Configuration | PQ | Small matches | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Tuned baseline | 0.34532 | 88 / 175 | 59.57% | 416 |
| Baseline crop plan, same output gate | 0.34518 | 95 / 175 | 60.11% | 424 |
| 24 ridge crops with the locked output gate | 0.34043 | 95 / 175 | 60.47% | 446 |

The 24-crop variant improved recall and fell short of the PQ target. It covered 175 of 175 small annotations at the 90% crop-coverage criterion, up from 173. The same-gate control accounted for all seven additional small matches. The paired bootstrap interval for the PQ change was −0.01671 to +0.00631. [Full result](ridge_confirmation.json)

## Ranked crop experiment

The second experiment scores potential crop centers with an 865-parameter MLP. The 22 inputs summarize local darkness, ridge response, texture and the second moments of dark pixels around each center. The training target is a candidate center within 20 pixels of the centroid of an existing 100–1200 pixel annotation. The ranker returns one score per center. The frozen segmenter still predicts the masks. This follows the separation of local proposals and feature-based discrimination explored by Qu et al. [Qu et al.](https://digitalcommons.njit.edu/fac_pubs/19704/)

The ranker was fitted on 241 deterministic samples from the checkpoint's training files. On the 47 tuning frames, its top 12 proposals per frame fell within 24 pixels of 135 of 194 small annotation centers, compared with 93 for raw ridge ranking. Both rankings used 32-pixel suppression between centers for this diagnostic.

The ranked preset keeps the baseline crop plan and evaluates up to 12 additional native-scale crops. It applies their probabilities within a tapered 64-pixel radius around each chosen proposal. The output gate uses both elongation and the best proposal score within 24 pixels of the predicted mask centroid. The selected settings improved tuning PQ from 0.36324 to 0.36593 and increased small matches from 97 to 100. A matched control uses the same gate and the original crops.

The ranked settings were locked using tuning data before each confirmation. The 48 confirmation frames are separate from ranker fitting and parameter selection. They were reused across the experiments, so the comparisons share the same sample.

A narrower rescue variant uses the same ranked centers to verify detections below 700 pixels. It admits new instances only when they are disjoint from the baseline masks and pass the contrast rank, shape and model-confidence gates. The balanced preset is its matched control. It runs the ranker before segmentation and uses the original crop plan for the model.

| Configuration | PQ | Small matches | Overall recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Tuned baseline | 0.34532 | 88 / 175 | 59.57% | 416 |
| Ranked crops and output gate | 0.34378 | 94 / 175 | 58.86% | 408 |
| Ranked crops and narrower rescue | 0.34502 | 107 / 175 | 62.97% | 470 |
| **Balanced preset with original crops** | **0.34556** | **108 / 175** | **63.15%** | 471 |

For the balanced preset, small recall rose from 50.29% to 61.71%. The PQ change was +0.00024 with a paired bootstrap interval of −0.00864 to +0.00940. The original crop plan with the proposal gate recovered 20 small matches. Extra ranked views did not improve PQ in the matched comparisons. [Ranked result](ranked_confirmation.json), [Rescue and matched-control results](ranked_rescue_confirmation.json)

## Manual head edits

Six hand-set variants were evaluated with the baseline crop schedule. They shift the primary bias by +0.35 or −0.35, scale the primary weights and bias by 0.8 or 1.25, or mix in the nearest trained auxiliary output with weights of 0.20 or 0.35. The 0.35 mixture includes a +0.20 logit bias. These edits apply to separate copies of the trained output convolutions in memory. The checkpoint file retains its original SHA-256.

The tuning winner scaled the primary head by 0.8 and used a 0.65 probability threshold. At the 475-pixel output floor, tuning PQ increased from 0.36324 to 0.36442. Its confirmation also tests the unmodified head under the same threshold.

| Configuration | Confirmation PQ | Small matches | False positives |
| --- | ---: | ---: | ---: |
| Tuned baseline | 0.34532 | 88 / 175 | 416 |
| Original weights at threshold 0.65 | 0.33877 | 88 / 175 | 449 |
| Head scaled by 0.8 at threshold 0.65 | 0.34082 | 88 / 175 | 441 |

The edit removed eight false positives compared with the original weights at the same threshold. It fell short of the tuned baseline. The balanced preset uses the original weights. [Manual confirmation](manual_head_confirmation.json), [Best tuning result per variant](manual_head_tune_best.json)

## Reproduce

```powershell
python -m inference_study.study tune
python -m inference_study.rescue tune
python -m inference_study.rescue tune --geometry
python -m inference_study.zoom tune
python -m inference_study.zoom tune --consensus
python -m inference_study.evidence
python -m inference_study.validate confirm
```

Run the ranked experiments with the fitted ranker present.

```powershell
python -m inference_study.ranked_inference tune
python -m inference_study.validate confirm --ranked
python -m inference_study.ranked_inference tune --rescue
python -m inference_study.validate confirm --rescue
python -m inference_study.manual_heads
python -m inference_study.validate confirm --manual
```

`python -m inference_study.ranker` fits the proposal ranker in a workspace without an existing fitted artifact. Raw probability maps, score grids and per-frame counts are written to `runs/ridge_proposals/`. The cache includes multiple full-frame maps per tuning image and uses several GB.
