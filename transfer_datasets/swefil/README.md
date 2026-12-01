# SWEFil overlap with Kaggle MAGFiLO

The complete [SWEFil release](https://huggingface.co/datasets/antonio-reche/SWEFil) is in `download/`, including both JSON splits and their images. The download manifest records the Hugging Face revision, file sizes, and SHA-256 hashes. The 554 images represent 277 unique observations. Raw and processed copies have identical polygon annotations. The comparison uses the processed images and counts each polygon once, excluding sunspots.

The Kaggle files supplied 8,199 masks from 707 training observations. The [public MAGFiLO annotation release](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/J6JNVK) supplied 2,045 masks covering all 180 local Kaggle test observations. There were no identical observation IDs or decoded pixel hashes across SWEFil and Kaggle.

## Mask comparison

The audit fits a limb circle to each solar disk, maps mask pixels onto the visible solar surface using SunPy's observation-time ephemerides, and projects them into each Kaggle frame within 62 days. It tries Howard, Snodgrass, and rigid solar rotation. The comparison uses the best projection by minimum bidirectional coverage and then IoU. Pixels within approximately 13 degrees of the limb are excluded because surface projection becomes poorly constrained there.

For the counts below, a candidate has IoU of at least 0.20, at least 65% coverage in both directions within 16 native pixels, at least 50% of the source mask visible, and at least 60 compared pixels per mask on the 1024-pixel grid. Counts are for SWEFil's training split and deduplicate across multiple MAGFiLO drawings. `mask_candidates.csv` also records weaker location matches for inspection.

| Kaggle split | Time window | Flagged SWEFil masks | Flagged SWEFil observations |
| --- | ---: | ---: | ---: |
| Train | 7 days | 138 | 43 |
| Test | 7 days | 42 | 20 |
| Train | 62 days | 167 | 49 |
| Test | 62 days | 57 | 31 |

The seven-day screen flagged different-UTC-date test matches in 18 SWEFil training observations. Several pairs were visually checked against the visible filament in both images. The largest IoU found against a Kaggle test mask was 0.7815, between `20170130055454Uh` in SWEFil and `20170129133714Th` in Kaggle test. In `overlap_examples.png`, orange shows the SWEFil outline after rotation on the right-hand image and cyan shows the MAGFiLO outline. The candidate counts are geometric flags, with uncertainty from changes in the filament, limb projection, and repeated activity in the same solar region.

## Date-based subset

`swefil_train_gap90_allowlist.csv` lists 36 SWEFil training observations and 410 filament masks. Every listed observation is more than 90 days from every Kaggle train and test observation, and all 36 fall outside the entire Kaggle acquisition span. The filter uses observation times alone. The 90-day buffer is an audit choice and does not certify the identity of structures across longer gaps.

## Reproduce the comparison

Run `python transfer_datasets/swefil/audit_overlap.py --dataverse PATH_TO_MAGFILO_JSON` from the repository with NumPy, OpenCV and SunPy installed. The original Dataverse JSON is available locally at `cache/magfilo_2024_v1.0.json`, which is also the script's default. The script expects the downloaded SWEFil files in `download/` and Kaggle files at `MAGFiLO_1.0_Kaggle_2026/`.
