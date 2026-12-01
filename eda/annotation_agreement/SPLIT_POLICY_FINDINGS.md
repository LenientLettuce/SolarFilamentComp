# Which split/merge policy better agrees with available reference annotations?

The mixed policy (single annotation below 2× the fragment-union area, fragments at or above 2×) has the highest point estimate against a third annotation set. However, the available independent-reference sample is small and uncertainty includes no improvement over always selecting fragments. This supports testing the mixed policy, not claiming a proven model-performance improvement.

**Additional Q2 policy:** retain the single annotation through the Q2 boundary (ratio ≤1.448988293), and use fragments above it. This chooses single masks in 121 of the 242 groups, versus 182 with the 2× rule. The Q2 cutoff comes from the already explored 242-group distribution, so it is an exploratory candidate rather than a threshold independently chosen from training data.

| Independent third-reference subset | Always fragments | Through Q2, then fragments | Below 2× single, otherwise fragments |
|---|---:|---:|---:|
| All available: 168 groups, 70 images | 0.245 | 0.263 | **0.277** |
| Internal tune: 6 groups, 3 images | **0.502** | 0.327 | 0.405 |
| Internal test: 8 groups, 3 images | 0.308 | 0.356 | **0.398** |

Against the independent third references, the Q2 rule is 0.0134 PQ below the 2× rule overall. The paired image-bootstrap 95% interval is −0.0576 to +0.0305, so the difference is not decisive. Against the two source drawings instead, the Q2 rule scores 0.517 overall and 0.556 on internal test, exceeding the 2× rule's 0.472 and 0.507; the source-drawing self-match limitation discussed below applies. The 2× rule remains the leading independent-reference point estimate; the Q2 rule remains a plausible ablation.

**What test data exists.** `MAGFiLO_1.0_Kaggle_2026/test` contains only images, with no local test annotations. Its PQ cannot be calculated. The prior experiment's internal split, recorded in `dense_run/temporal_split_audit.csv`, has 27 test images; only five contain any of the 242 split/merge comparison groups. Three have a third annotation set suitable for the comparison below. The internal test labels have already been explored in this EDA, so these results are exploratory rather than a fresh final test.

**Policies.** Always select fragments; always select the single annotation; or select the single annotation if its area divided by the fragment-union area is less than 2, otherwise select fragments. The single annotation is not necessarily larger in every group: ratios below 1 are possible. No additional area cap is imposed above 8.47×; that is the observed maximum, not a policy parameter.

**Method.** Treat the original annotation masks selected by each policy as hypothetical predictions. Use the current `pipeline.evaluate.score_drawing` implementation, which matches one-to-one at IoU > 0.5, and pool its TP, FP, FN and summed IoU into PQ. This measures the label convention's agreement with reference annotations. It is not a trained model's PQ and does not measure whether training will successfully learn that convention.

First compare each candidate with both drawings that supplied the choice. Then, wherever the image has a third drawing, compare candidates with spatially related instances from that third drawing, which was not used to construct that pair's candidates. Relation requires at least 20 shared pixels and 25% of the smaller instance, using either candidate. Seven of 175 third-drawing opportunities have no related annotation and are excluded from the split-convention comparison. Third instances with no overlap to either candidate cannot be reliably attributed to this filament; that limitation also applies to the independent-reference diagnostic.

Each split/merge comparison group is scored locally. Unaffected filaments are excluded. These PQs are not full-image or full-dataset PQ scores, and local related-instance selection cannot establish a perfect filament correspondence. Different pairs on the same three-drawing image are correlated; the bootstrap resamples whole images.

| Independent third-reference subset | Always fragments | Always single | Mixed 2× rule |
|---|---:|---:|---:|
| All available: 168 groups, 70 images | 0.245 | 0.216 | **0.277** |
| Internal training: 154 groups, 64 images | 0.231 | 0.224 | **0.262** |
| Internal tune: 6 groups, 3 images | **0.502** | 0.135 | 0.405 |
| Internal test: 8 groups, 3 images | 0.308 | 0.157 | **0.398** |

The mixed rule improves the all-available point estimate by 0.031 PQ over always selecting fragments. Its image-bootstrap 95% interval for the difference is **−0.047 to +0.111**. For the small internal test subset, the difference is +0.090, with interval **−0.052 to +0.658**. The tune subset favors always selecting fragments, illustrating the instability of conclusions from three images.

The ratio breakdown against third annotations is consistent with the proposed policy:

| Single / fragment-union ratio | Groups | Always fragments | Always single |
|---|---:|---:|---:|
| Below 2× | 120 | 0.229 | **0.275** |
| At least 2× | 48 | **0.280** | 0.090 |

**Why also scoring the two source drawings gives a different answer.** Across all 242 groups, scoring against both source drawings gives PQ 0.588 for fragments, 0.408 for the single annotation, and 0.472 for the mixed rule. On the internal test's 11 groups, the respective values are 0.596, 0.390 and 0.507. Each candidate is copied directly from one reference drawing, creating perfect self-matches. Those self-matches contribute multiple exact TPs for the fragment candidate and one for the single candidate. This explains a mechanical advantage to fragments in this diagnostic and is why source-drawing agreement alone cannot demonstrate which choice generalizes better.

**Recommendation.** Keep the mixed 2× policy as the leading training ablation, alongside an always-fragments baseline. The independent-reference point estimates support retaining single annotations when the fragment union has comparable area and retaining fragments when the single annotation is much more extensive. Do not present this as an established improvement in actual model PQ. A controlled training comparison with equal file splits, training budget, and unchanged original evaluation annotations is needed. Because these internal test labels have now been inspected, use a fresh frozen holdout or later external labels for a final unbiased performance claim.

No notebook, pipeline code, source annotation, or cache was changed. Only EDA scripts and outputs were added.

Artifacts: [summary](split_policy_pq_summary.csv), [per-reference counts](split_policy_pq_detail.csv), [paired image-bootstrap intervals](split_policy_bootstrap.csv), and [third-reference availability](split_policy_third_drawing_availability.csv). Reproduce with `.venv/Scripts/python.exe eda/annotation_agreement/compare_split_policies.py`.
