# Filament-by-filament agreement, allowing split/merge annotations

Follow-up focused on what to do when matched masks differ: [extent versus fragmentation diagnosis and handling](MATCHED_EXTENT_FINDINGS.md).

Allowing one-to-many matches materially improves agreement for fragmented filaments. Across matched filament groups, median IoU is **0.582**. However, unmatched annotations and differences in filament width and extent remain substantial.

**How filaments were compared.** I computed the complete instance-to-instance IoU matrix for every pair of drawings of the same image. Two annotations are linked if they intersect by at least 20 pixels and cover at least 25% of the smaller annotation. Connected components in that bipartite overlap graph define filament correspondence groups. Each annotation participates in exactly one group per drawing comparison. An annotation with no link remains unmatched; it is not silently discarded.

For a one-to-many match, the fragments are combined on their own side before calculating IoU:

`IoU = intersection(A, union(B1, B2, B3)) / union(A, B1, B2, B3)`

This counts the same filament once and avoids treating each fragment as a separate failed match. Chirality categories do not constrain spatial matching. Many-to-many groups are allowed and flagged; none occurred at the primary 25% criterion. Grouping is based on overlap, so an entirely displaced annotation can remain unmatched even if an expert would recognize the same physical structure. These are candidate correspondences, not manually verified identities.

The analysis covers the same 598 drawing comparisons from all 296 multiply annotated images. These are comparison events, not a count of unique physical filaments: an annotation in a three-drawing image participates in two comparisons. Every group receives equal weight, regardless of pixel area. Large masks therefore do not dominate the score as they can in an image-wide foreground union.

| Comparison type | Groups | Mean IoU | Median IoU | Middle 50% |
|---|---:|---:|---:|---:|
| One filament vs one filament | 2,910 | 0.568 | 0.588 | 0.489–0.664 |
| One filament vs multiple fragments, either direction | 242 | 0.472 | 0.489 | 0.389–0.575 |
| All matched filament groups | 3,152 | 0.560 | 0.582 | 0.477–0.659 |
| Matched groups plus every unmatched annotation scored zero | 4,575 | 0.386 | 0.491 | 0.000–0.624 |

Of matched groups, **70.9% exceed IoU 0.50**. This is conditional on finding an overlapping counterpart. There are also **1,423 unmatched annotation appearances**: 709 on one side and 714 on the other. They account for 17.8% of the 7,999 annotation appearances across comparisons. Counting each unmatched annotation as its own zero-IoU group is an explicit reporting convention; there is no verified shared-filament denominator for these cases.

![Filament-level distributions](filament_agreement.png)

**Splitting explains a meaningful part of the mismatch.** For the 242 split/merge groups, mean IoU rises from **0.326** using only the best individual fragment to **0.472** using the combined fragments. Median IoU rises from **0.327 to 0.489**. This is a paired comparison on the same groups. It isolates the benefit of allowing fragments; comparing the old whole-image IoU directly against matched-only filament IoU would mix a change in matching with exclusion of unmatched objects.

For example, `20120610175114Mh.jpeg` has three separate annotations corresponding to one long annotation in the other drawing. The best individual pair has IoU **0.259**, but their combined IoU is **0.610**. Another example, `20150421140454Bh.jpeg`, rises from **0.389 to 0.701** when two fragments are combined.

![Examples where combining fragments recovers agreement](filament_split_merge_examples.png)

**Even corresponding single filaments differ in width, endpoints, and local trajectory.** The one-to-one examples below come from approximately the 10th, 50th, and 90th percentiles of matched one-to-one IoU. They have IoUs 0.374, 0.588, and 0.724. The overlays show that a filament can be clearly recognized by both annotation sets while its thin mask still has modest IoU.

![One-to-one filaments at low, median, and high agreement](filament_one_to_one_examples.png)

**The aggregate finding is stable to the grouping criterion.** Repeating the analysis with overlap requirements of 10%, 25%, and 50% of the smaller annotation gives matched-group mean IoUs of 0.561, 0.560, and 0.561, respectively; medians are 0.582 throughout. This is a sensitivity check on overlap-based grouping, not proof that every correspondence is correct. It does not test other matching strategies or the 20-pixel minimum.

For completeness, the simpler directional best-match metric—take each individual annotation's highest IoU against any single annotation in the other drawing, allowing counterpart reuse and including zeros—has mean **0.438** and median **0.523**. It is less suitable for judging the split/merge cases because it never combines fragments.

The practical conclusion is that annotation granularity accounts for some low IoU, especially in long filaments. Filament-level matched agreement is higher than the earlier image-wide median suggests, but sizeable boundary/extent disagreement and unmatched regions remain. Grouped semantic IoU and the existing strict instance metric answer different questions; retain both when diagnosing model performance.

Outputs: [every filament group and its annotation IDs](filament_groups.csv), [group summary](filament_group_summary.csv), [grouping sensitivity](filament_groups_sensitivity.csv), and [filament review queue](filament_review_queue.csv). Reproduce with `.venv/Scripts/python.exe eda/annotation_agreement/filament_groups.py`. The script checks that every annotation is assigned exactly once per drawing comparison, that unmatched groups score zero, and that scores equal intersection divided by union. Only original annotations and images are read; no training targets are changed.
