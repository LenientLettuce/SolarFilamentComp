# The Nightmare Spell

## Final run

**Full-frame test PQ was 0.402631 across all 180 MAGFiLO test images.** This was
a local evaluation against the public Dataverse annotations, covering 288
annotator drawings and 2,045 filament masks. The run had 1,159 true positives,
666 false positives, and 886 false negatives. Precision was 63.51% and recall
was 56.67%. [Dataverse release](https://doi.org/10.7910/DVN/J6JNVK) ·
[Stored test annotations](../MAGFiLO_1.0_Kaggle_2026/test/annotations_dataverse/test_annotations.json)

| Evaluation set | Frames | Full-frame PQ |
|---|---:|---:|
| [MAGFiLO test with public labels](SPINE%20Nightmare/test_dataverse/metrics.json) | 180 | **0.402631** |
| [Development validation](SPINE%20Nightmare/ranker/metrics.json) | 106 | 0.414874 |
| [Validation held out from post-processing tuning](SPINE%20Nightmare/ranker/metrics.json) | 53 | 0.414605 |

The final run uses the balanced ridge router at cutoff `0.08343505859375`, the
epoch-42 SPINE detector with [32 px contrast enhancement](SPINE_Contrast.md),
and the five-member standalone ranker fine-tuned on candidates from the new
segmenters. The router and the ranker's image features use original grayscale
frames. The segmenters use the enhanced frames with three-view test-time
augmentation and Hann blending. [Active inference configuration](active_inference.json) ·
[Test checkpoint hashes](SPINE%20Nightmare/test_dataverse/provenance.json)

| Segmenter | Checkpoint epoch | Mask threshold | Minimum area (px²) | Bridge |
|---|---:|---:|---:|---|
| [Base](SPINE%20Nightmare/base/best_model.pth) | 26 | 0.30 | 100 | Disabled |
| [Small](SPINE%20Nightmare/small/best_model.pth) | 6 | 0.25 | 100 | Low threshold 0.20, gap 12 px, radius 2 px |
| [Large](SPINE%20Nightmare/large/best_model.pth) | 1 | 0.35 | 100 | Low threshold 0.20, gap 24 px, radius 2 px |

Each ranker member was fine-tuned for five epochs. The selected epochs were
**4, 3, 5, 5, and 3**. The rank cutoff is **0.3125**, with candidate edits
disabled. The ranker workflow uses 500 fitting frames, 50 checkpoint-selection
frames, and 51 cutoff-calibration frames from the training split. Segmenter
post-processing was tuned on 53 development validation frames.
[Ranker selection](SPINE%20Nightmare/ranker/selection.json) ·
[Post-processing tuning](SPINE%20Nightmare/validation/tuned/selection.json)

From the repository root:

```powershell
.\.venv\Scripts\python.exe 'the Nightmare Spell/inference.py' --image 'path/to/image.jpeg' --output predictions.json
```

From the same directory, run
`.\.venv\Scripts\python.exe 'the Nightmare Spell/evaluate_magfilo_test.py'`
to reproduce the test evaluation with the saved public annotations.

## Archived runs

The previous 50/50 doubled-ranker pipeline scored 0.426890 PQ on 106
development validation frames. The one-hour ranker continuation scored
0.414009 on all 106 frames and 0.417429 on the 53 held out from tuning.
[Historical 50/50 report](standalone%20ranker%202x/run_001/report/REPORT.md) ·
[Ranker continuation code](continue_ranker_hour.py)

The widened router increased tile average precision from 0.855670 to 0.873006.
Tile recall went from 0.965256 to 0.960802, and the mean tile count went from
55.20 to 53.14. SPINE continuation started at epoch 42 and ended at epoch 90
with validation soft Dice of 0.675997. Epoch 42 remained best at 0.681612.
[Router and SPINE continuation code](train_router_and_spine.py)

The frozen runtime also checks the router bundle's three original segmenter
checkpoints by SHA-256 at startup. The required checkpoint paths are listed
in the [runtime dependency manifest](standalone%20ranker%202x/run_001/runtime_dependencies.json).
