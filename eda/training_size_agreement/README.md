# Training size and one-to-one agreement

Reproduce from the repository root:

```powershell
.venv/Scripts/python.exe eda/training_size_agreement/analyze.py
```

The source is the original training COCO JSON, before annotation-policy replacements. The main figure covers the entire supplied training source; `summary.json` also separates the repository's fitting and validation split.

Size is the number of foreground pixels after COCO rasterization at native 2048 × 2048 resolution, rather than bounding-box area. Each original annotation is counted once in the size distribution. These are annotated instances, not deduplicated physical filaments: the same image can have several drawings.

For every pair of drawings of the same image, construct a bipartite graph with an edge for any positive mask intersection. Retain only components containing exactly one annotation from each drawing. Discard isolated annotations, one-to-many, many-to-one, and many-to-many components. This conservative rule also rejects groups connected by small incidental intersections. Correspondence is spatial and independent of chirality category. Completely disjoint masks are unmatched, even if they are close; the 3-pixel tolerance is used for scoring, not for deciding identity. The source does not establish annotator identities; comparisons are between drawing records. All three drawing pairs are included for three-drawing images.

Foreground agreement at 3 pixels is:

`[count(A pixels within 3 pixels of B) + count(B pixels within 3 pixels of A)] / [area(A) + area(B)]`

Distances are Euclidean and inclusive of exactly 3 native pixels. Exact overlap has distance zero. The main aggregate is the arithmetic mean across matched pairs, so each comparison receives equal weight. A pooled, area-weighted score is also saved separately. The boundary score is the harmonic mean of the two directional boundary-coverage fractions at the same tolerance, using an inner 8-neighbor boundary. These scores are not tolerance-adjusted IoU. Exact Dice and IoU are included in the detailed CSV for reference.

Agreement by size uses the mean of the two matched mask areas. The size chart and agreement chart therefore have different denominators: individual annotation records versus retained pair comparisons. Small bins may have very few valid matches. The agreement is conditional on one-to-one overlapping counterparts and does not measure annotation completeness. Comparison events within an image are correlated; no independent-sample confidence intervals are claimed.

`all_correspondence_groups.csv` records retained and excluded groups with their IDs. `matching_sensitivity.csv` compares the conservative graph counts with the earlier criterion requiring at least 20 overlapping pixels and 25% of the smaller mask. `one_to_one_examples.png` shows examples near the 10th, 50th and 90th percentiles of foreground agreement. All data tables, source hash, metrics and definitions are saved alongside the figures.
