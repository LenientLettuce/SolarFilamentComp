# The Nightmare Spell

Nightmare Spell accepts native 2048 × 2048 grayscale GONG Hα frames and returns instance masks as COCO run-length encodings.

## Run inference

Install the packages in [reqs.txt](../reqs.txt) in your Python environment. Use a CUDA-enabled PyTorch installation for GPU inference and the full MAGFiLO evaluator. From the repository root with that environment active:

```powershell
python "the Nightmare Spell/inference.py" --image "path/to/frame.jpeg" --output predictions.json
```

The [active settings](active_inference.json) use the original epoch-26 base segmenter, the epoch-36 small expert, and the epoch-1 large expert with 32, 8, and 48 px SPINE growth respectively. The small expert also uses frozen image-only normalization. Routing and ranker descriptors use the original image. The runtime generates SPINE views and tiles as needed.

| Runtime files | Purpose |
| --- | --- |
| [SPINE model bundle](SPINE%20Nightmare/) and [epoch-42 SPINE detector](spine_proposal_run_005/spine_proposal.pth) | Segmenter weights, expert overrides, ranker weights and ranker training manifest |
| [Frozen ridge router](MOAB_50_50_balanced_ridge_validation_20261119/) and [dependency manifest](standalone%20ranker%202x/run_001/runtime_dependencies.json) | Tile routing code, weights, settings and the original expert files verified at startup |
| [SPINE inference](spine_nightmare.py), [MOAB](../MOAB/), and [shared pipeline](../pipeline/) | Preprocessing, tile inference, candidate masks, ranking, and scoring |

## Evaluate on MAGFiLO

Place the 707 labeled Kaggle training frames and 180 competition test frames at the following paths. Save the public `magfilo_2024_v1.0.json` annotation release from [Harvard Dataverse](https://doi.org/10.7910/DVN/J6JNVK) at the indicated path. The evaluator selects the test annotations by filename and writes their provenance.

```text
MAGFiLO_1.0_Kaggle_2026/
  train/
    MAGFiLO_1.0_Annotations_kaggle2026_train.json
    train_images/
  test/
    test_images/
    annotations_dataverse/magfilo_2024_v1.0.json
```

```powershell
python "the Nightmare Spell/evaluate_magfilo_test.py" --output-dir "runs/magfilo-active"
```

| Configuration | Frames | Public-label PQ |
| --- | ---: | ---: |
| Active manuscript configuration, one orientation | 180 | 0.393548 |
| Manuscript configuration, four-view pixel vote | 180 | 0.394579 |
| Archived uniform 32 px configuration | 180 | 0.402631 |

The [manuscript evaluation data](Image%20and%20Vision%20Computing/evaluation_data.zip) records the active test predictions' score terms. For the archived configuration, see the [recorded scores](SPINE%20Nightmare/test_dataverse/metrics.json) and [checkpoint provenance](SPINE%20Nightmare/test_dataverse/provenance.json). The journal materials are indexed in the [paper README](Image%20and%20Vision%20Computing/README.md).
