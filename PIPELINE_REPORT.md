# Solar Filament Pipeline: Status Report

Date: 2026-10-14. Covers branches `main`, `minhaj` and `mustafa` after `git fetch` (latest commit on any branch: `e5b8c9f`, 2026-10-01).

## 0. Update (2026-10-14): `pipeline` branch

Branch `pipeline` starts from `origin/mustafa`, so it contains all three branches. It adds the `pipeline/` package and `Pipeline.ipynb`. Existing notebooks, `filament_cache.py`, `build_cache.py` and `train_val_split.json` are unchanged.

| Module | Role |
|---|---|
| `pipeline/data.py` | Paths and a split by file name (`splits/split_by_file.json`: 601 train / 106 validation files) |
| `pipeline/models.py` | Notebook U-Net and BCE+Dice loss, copied unchanged; loads checkpoints in the notebook's format |
| `pipeline/train.py` | Trains on cached 512 tiles: filament tiles only by default (`--neg-ratio` adds empty tiles), flip/rot90 augmentation, the notebook's training loop |
| `pipeline/predict.py` | Cuts a 2048 image into 512 tiles, predicts, stitches back to 2048 (4×4 grid, or overlapping tiles with blending), then threshold, closing, connected components and a minimum-area filter |
| `pipeline/submission.py` | RLE counts (Fortran order), CSV writer, pre-upload validator |
| `pipeline/evaluate.py` | Pooled PQ per annotator drawing, plus the other rubric metrics; sweeps post-processing settings and saves the best |
| `pipeline/check.py` | Self-tests: RLE orientation, exact stitching, connected components, PQ arithmetic, CSV round trip |

The evaluator was checked against real labels. Scoring one annotator against the others gives PQ 0.343 over the 296 files with several annotators, matching the inter-annotator figure published elsewhere.

## 1. Summary

- The repository has **data loading, tiling, a tile cache, U-Net training, and three experiment notebooks**. Nothing has run on the test set yet.
- **Missing pieces between the model and a submission:** inference on test images, stitching tiles back into a 2048×2048 map, splitting that map into one mask per filament, RLE encoding, writing the CSV, and a local metric that matches the leaderboard.
- **The competition scores separate filaments, not pixels.** The leaderboard metric is Panoptic Quality (PQ) at IoU > 0.5. Every number the repo has recorded so far is pixel Dice/IoU. Those numbers do not predict the leaderboard score.
- **The training notebook leaks validation data.** It splits by annotation record, not by image file, so 98 of the 162 validation images also appear in training. Its reported validation Dice of 0.67 is inflated.
- **There is no 128-pixel tiling anywhere in the repo.** The training notebook and the cache use 512×512 tiles (16 per image). The experiment notebooks downscale the whole image to 256 or 512 px and do not tile. See Questions.

## 2. Competition facts that shape the pipeline

From the dataset files (checked locally):

| Fact | Value |
|---|---|
| Train images | 707 unique JPEGs, all 2048×2048 |
| Annotation records | 1,154 records for those 707 files. 296 files were drawn by 2–3 annotators, and each drawing has its own `image_id` |
| Filaments | 8,199. Categories: Left 2,535 / Right 2,590 / Unidentifiable 3,074 / Ambiguous 0 |
| Fields per filament | polygon `segmentation` (always 1 polygon), `spine`, `bbox`, `area`, `category_id` |
| Filament size | median area 1,228 px (≈0.03% of the image); 41% are under 1,000 px; median bbox long side 96 px; 90th percentile 233 px; max 1,067 px |
| Filaments per drawing | median 7, max 26 |
| Test images | 180, no labels |

**Official Kaggle "Submission File" text (pasted by the team, 2026-10-14):**
- Upload a single CSV for the whole test set, one row per predicted filament, with columns `filament_id,segmentation_rle`.
- `filament_id` is `<image id>_<n>`; the suffix only has to make rows unique.
- `segmentation_rle` holds pycocotools RLE counts only, with no size field (every image is 2048×2048) and no quotation marks.
- Predictions are matched to ground truth by overlap, not by index.
- The submission section still says the scoreboard shows "mean Dice". The Overview, however, strikes out Dice and names **Panoptic Quality** as the primary metric for the leaderboard (updated Aug 7). The organisers also announced that "any PQ score of greater than 0.35 is of great value".
- **Final ranking rubric:**
  - 70% quantitative: PQ, plus distributions of Dice, IoU, and one-to-many / many-to-one relations.
  - 30% qualitative: pipeline description, how the predicted shapes look on the images, and code quality (modularity and documentation).
  - The Overview also mentions end-to-end computational efficiency.
- **Deadline: Nov 15, 2026, 11:59 pm CDT.** The final submission needs:
  - a 4-page report (Overleaf template);
  - a public Git repository with `requirements.txt` listing pinned versions;
  - a Jupyter notebook that shows the entire pipeline;
  - no extra files needed to reproduce the submitted predictions.
- At inference, only the provided test H-alpha images may be used.

From external sources (the parts not covered above are unconfirmed):

- Competition: [Solar Filament Segmentation Challenge 2026](https://www.kaggle.com/competitions/filament-segmentation-2026), part of the IEEE BigData 2026 Cup.
- **Submission:** a CSV with columns `filament_id,segmentation_rle`. There is one row per predicted filament. `filament_id = <image stem>_<n>`. `segmentation_rle` holds only the pycocotools compressed-RLE `counts` string, with no size field (every image is 2048×2048). An image with no predictions contributes no rows.
- **Leaderboard metric:** PQ = Σ IoU(matched) / (TP + 0.5·FP + 0.5·FN), where a prediction matches a filament when IoU > 0.5. The metric ignores class, so chirality labels are not scored. According to the organisers' self-evaluation notebook, predictions are matched **against each annotator's drawing separately**, and TP/FP/FN are pooled across all drawings.
- **Final ranking** (reported by one team): 70% quantitative results (PQ plus distributions of Dice and IoU and counts of fragmented or merged filaments) and the rest from a written report.
- Reference points from a public team repo: about 0.37 public-leaderboard PQ for a U-Net alone and 0.42 validation PQ for a U-Net combined with YOLO detectors. Two human annotators of the same image agree at only about 0.34 PQ, so annotator disagreement limits how high anyone can score.

Implications:

1. The output has to be **separate masks, one per filament**, not one binary map. The step that splits the map into filaments matters as much as the model.
2. A wrong prediction costs twice as much as a missing one. A prediction below 0.5 IoU adds 1.0 to the PQ denominator (0.5 FP + 0.5 FN). Leaving that filament out adds only 0.5 (FN). Filtering out small, doubtful components therefore raises the score.
3. pycocotools expects column-major (Fortran-order) arrays. If a row-major mask is passed, the encoding still succeeds but describes a transposed mask, which scores about 0.
4. Tile borders split many filaments: 80% cross a 128 px grid line, 55% cross a 256 px line, and 31% cross a 512 px line. Stitching is required at any tile size. 128 px tiles are also smaller than most filaments (median 96 px long, 90th percentile 233 px), so the model would see too little context around each one.

## 3. Branches

```
e6668f7 … c560f13            main   (= origin/main)
            └ 9fe7d73        minhaj (= origin/minhaj; adds tile cache)
                └ 90dce23 → a2c859a → e5b8c9f   origin/mustafa (adds tests/ notebooks + poc_outputs/)
```

History is linear: `mustafa` contains `minhaj`, which contains `main`, so each can be fast-forwarded into the next with no conflicts. Local `main` and `minhaj` were already up to date, and `git pull` changed nothing. The only new remote work is `origin/mustafa`, which has no local branch yet.

## 4. What exists

| Component | Where | State |
|---|---|---|
| Load COCO JSON, view annotators side by side | `AnalyzeFilaments.ipynb` cells 2–6, `basictest.py` | Works |
| Train/val split | `AnalyzeFilaments.ipynb` cell 8, saved as `train_val_split.json` | **Leaks**: splits by `image_id`, so the same JPEG lands in both sets (§5.1) |
| Polygon to mask, 512 px tiling | `AnalyzeFilaments.ipynb` cell 11 | Works. Keeps only tiles that contain filament (§5.2) |
| Persistent tile cache (SQLite + zlib) | `filament_cache.py`, `build_cache.py`, `CACHE.md` | Works and can resume. Not yet wired into the notebook. One mask per annotator drawing, 512 px tiles, no overlap |
| U-Net (4-level, base 32) with BCE+Dice loss, AMP, checkpoints | `AnalyzeFilaments.ipynb` cells 19–26 | Trained for 10 epochs on an RTX 4060. Validation tile Dice 0.67 (leaked, positive tiles only). The first run collapsed to Dice ≈0 (`training_history_old.csv`) |
| Best/worst prediction gallery | cell 27 | Per-tile only |
| Plain vs CLAHE(+gamma) small U-Net | `tests/Filament_Background_Gamma_UNet_POC.ipynb` | Whole image resized to 512, annotators merged by union, file-disjoint split. Test pixel Dice 0.65 (plain) vs 0.61 (CLAHE), so CLAHE did not help |
| Channel pruning (network slimming) | `tests/Filament_CLAHE_UNet_Pruning_Comparison.ipynb`, `poc_outputs/clahe_bn_sparsity_comparison/` | 256 px whole image. 68% fewer parameters with the same Dice (0.64 vs 0.63) and no speed gain (0.99×) |
| "Component detection" | `tests/Connected_Components_Comparison.ipynb`, `connected_components_graphs/` | Classical method, no model: dark-response threshold, then a pure-Python BFS flood fill with an intensity tolerance and a width filter. Run on 3 training images for visual comparison only. **Not compared with ground truth and not applied to model output** |

## 5. Problems found

1. **Split leakage.** `train_val_split.json` lists 983/171 annotation records but only 643/162 unique files, and **98 files appear in both sets**. Fix: split by `file_name`, or better by observation date or by group, so that consecutive days don't fall on both sides.
2. **Positive-only tiles.** Training and validation both use only tiles that contain filament, chosen by an unseeded `random()` with 60% sampling. The model never learns empty disk or limb, so it will over-predict on full images. Validation numbers also ignore false positives.
3. **Metric mismatch.** Every metric in the repo is pixel Dice/IoU at threshold 0.5. `dice_coefficient` is averaged per batch and computed inside autocast. None of these predict PQ.
4. **Experiments downscale the image.** At 256 px, a median filament shrinks to about 19 px of area and thin filaments disappear. Results from 256 px and 512 px whole-image runs do not tell us how a native-resolution pipeline will perform.
5. **Annotator merge.** The experiments merge annotators by union. The union is wider than any single drawing, and the metric compares against each drawing separately. The union can also join neighbouring filaments into one, which costs points on the merged-filament count.
6. **The pruning work doesn't help the score.** It does not change PQ, and inference time is not a constraint. Treat it as optional, unless it is a course requirement (see Questions).
7. **Small problems:**
   - The notebook imports `torchao` (unused, and missing from `reqs.txt`).
   - `.cuda()` is hard-coded in cell 19.
   - Paths use Windows backslashes.
   - The notebook is 8 MB because it includes outputs, and 7 MB PNGs plus checkpoints are committed to git.
   - The connected-components BFS is pure Python. `cv2.connectedComponentsWithStats` does the same job in milliseconds.

## 6. What's missing, in order

| # | Step | Notes |
|---|---|---|
| 1 | **File-disjoint split** (by file name; ideally grouped by date) | Replaces `train_val_split.json`. Every number after this depends on it |
| 2 | **Local PQ evaluator** that matches the organisers' method | Greedy IoU > 0.5 matching per annotator drawing, pooled TP/FP/FN/ΣIoU. Also report precision, recall, matched Dice/IoU distribution, fragmented and merged filament counts, hit/miss rate |
| 3 | **Baseline 0**: classical connected components as a submission | Gives a PQ floor and tests steps 6–8 end to end before any model is involved |
| 4 | **Training fix** | Native-resolution 512 tiles, including empty tiles at a set ratio, flip/rot90 augmentation. Target choice: one sample per annotator drawing (the cache already does this) or the averaged annotator mask as a soft target. Avoid the union |
| 5 | **Tiled inference + reconstruction** | Sliding window of 512 with stride 256–384. Blend probabilities into a 2048² canvas with a weight that fades toward tile edges (cosine or Gaussian), divided by the summed weights. Optional flip test-time augmentation. Multiply by a solar-disk mask |
| 6 | **Instance extraction** | Threshold, morphological open/close, 8-connected components, drop components below a minimum area. Optionally split touching filaments with watershed. Tune threshold, minimum area and morphology on validation PQ (§2, point 2) |
| 7 | **Encoding + CSV** | `pycocotools.mask.encode(np.asfortranarray(m))`, decode `counts` to str, id `<stem>_<n>` |
| 8 | **Submission validator** | See §7 |
| 9 | Later improvements | Larger encoder (pretrained), 1024 tiles or a multi-scale model, an instance model (Mask R-CNN / YOLO-seg) combined with the U-Net |

Reconstruction must be tested before it is trusted. Tiling a ground-truth mask and stitching it back should reproduce the original exactly. Predicting tile-by-tile and predicting on the full image (if it fits in memory) should give nearly identical maps.

## 7. Evaluation criteria for a submission

A submission goes to Kaggle only if all of the following hold.

**A. Format (hard gate, automated):**
- The header is exactly `filament_id,segmentation_rle`. Every `filament_id` is unique and matches `^<stem>_\d+$`, where `<stem>` is one of the 180 test file stems.
- Every row decodes with `size=[2048,2048]` to a non-empty mask. Re-encoding gives the same string. The counts contain no commas, quotes or newlines.
- An orientation check passes: an asymmetric mask encoded and then decoded comes back untransposed.
- Within one image, masks do not overlap (or overlaps are deliberate and documented).

**B. Score (the number that decides):**
- Pooled PQ on the held-out, file-disjoint validation set, computed by our evaluator. It must beat the current best submission, and Baseline 0 for the first submission.
- Thresholds and minimum area are tuned on one half of the validation set and checked on the other half, so tuning doesn't overfit to one set.

**C. Sanity checks (reported, not gates):**
- Predicted filaments per image should be close to the training median of 7.
- Predicted area distribution against ground truth, and no predictions off the solar disk.
- Fragmented and merged filament counts, precision, recall, hit/miss rate, and the matched Dice/IoU distribution. The final rubric asks for these.
- Inter-annotator PQ (about 0.34) as a reference for what humans achieve.

**D. Reproducibility:**
- Fixed seed. Split file, checkpoint, and post-processing settings saved alongside each CSV.
- One command produces the CSV from the checkpoint.

## 8. Questions

1. **"128 blocks":** the repo only has 512 px tiles. Does unpushed local code use 128, or did you mean 512 (16 tiles per image)? Section 2 argues against 128.
2. **Deadline and submission limits:** what is the final Kaggle deadline and the daily submission cap? Is a written report or paper required? This sets how much of §6 step 9 is realistic.
3. **Pruning and compression:** is it a course requirement (the paths mention ADIP)? If not, I'd stop that work and focus on PQ.
4. **Compute:** is training local only (RTX 4060, 8 GB) or also on Kaggle GPUs? This decides tile size, batch size and encoder.
5. **Code layout:** should the pipeline live in `.py` modules (`train.py` / `predict.py` / `evaluate.py` reusing `filament_cache.py`) with notebooks only for viewing results, or stay in the notebook?
6. **Branches:** should `mustafa` be fast-forwarded into `minhaj` and `main` now? It has no conflicts.
7. **Kaggle Overview:** can someone with access confirm the submission format and metric in §2? I could not load that page.

Sources: [IEEE BigData Cup 2026](https://bigdataieee.org/BigData2026/cup/), [AAS Solar News announcement](https://solarnews.aas.org/2026/solar-filament-segmentation-challenge-2026/), [ameyypawar/filament-seg](https://github.com/ameyypawar/filament-seg) (competition format, PQ method, organiser-notebook pooling, reference scores; this is a third-party repo).
