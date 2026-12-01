# Filament annotation agreement EDA

Follow-up: [filament-by-filament analysis allowing one-to-many matches](FILAMENT_FINDINGS.md) separates filament shape agreement from differing annotation counts and fragmentation.

The large mismatches are real in the supplied labels. There are two distinct problems: annotators trace the same structure with different widths or endpoints, and annotators select different structures altogether. Some also split a long structure into separate instances. Small global coordinate shifts do little to explain the worst cases.

This analysis reads the original training JSON and JPEGs; it does not run a model or alter training data. Outputs live in this directory. Reproduce with `.venv/Scripts/python.exe eda/annotation_agreement/analyze.py`, followed by `.venv/Scripts/python.exe eda/annotation_agreement/check_spatial_offsets.py` from the repository root.

**Scope and measurement.** The dataset has 707 distinct images, 1,154 drawing records, and 8,199 instance annotations. Of the images, 411 have one drawing, 145 have two, and 151 have three. All 296 repeated images were analyzed, giving 598 pairs. These are annotation-set comparisons; the JSON does not explicitly identify annotators, so drawing-ID prefixes were not interpreted as persistent person identities.

Polygons were rasterized at native 2048 × 2048 resolution using COCO's rasterizer. Foreground IoU compares the union of instances in each drawing, ignoring chirality categories. It excludes shared background: reporting whole-image pixel accuracy would hide this problem. Every matching comparison uses drawings of exactly the same filename.

| Measurement | Result |
|---|---:|
| Median pairwise foreground IoU | 0.472 |
| Middle 50% of pairwise IoUs | 0.370–0.547 |
| Mean IoU, giving each image equal weight | 0.459 |
| Image bootstrap 95% interval for that mean | 0.445–0.474 |
| Pairs with IoU below 0.50 | 358 / 598 (59.9%) |
| Pairs with IoU below 0.25 | 52 / 598 (8.7%) |
| Pairs with no foreground overlap | 2 |
| Median one-to-one instance F1 at IoU > 0.50 | 0.542 |

The bootstrap resamples images, preserving dependence between the three pairs from a three-drawing image. Its interval describes sampling variation within these repeated-image records; it does not establish how representative they are of the singly annotated images.

![Overview](overview.png)

**Boundary differences explain part of the disagreement.** For each foreground pixel, I measured distance to the nearest foreground pixel in the other drawing, symmetrically across both drawings. The median supported fraction rises from 64.1% at exact overlap (Dice) to 76.8% within 3 pixels, 84.1% within 10 pixels, and 87.7% within 25 pixels. These tolerant fractions are diagnostics, not IoU scores.

This is consistent with different widths, endpoints, and small local offsets on thin structures. However, pooled across pairs, **48.9% of exclusive/disputed foreground pixels are farther than 10 pixels from the other drawing**. That denominator is only pixels belonging to one drawing, whereas the tolerant fractions above include shared foreground too. A wide boundary tolerance does not reconcile all selected regions.

**Some annotators choose entirely different regions.** In `20210626133950Bh.jpeg`, one drawing has three instances and the other has one, with no overlap or even support within 10 pixels. Their total areas are relatively similar (smaller/larger = 0.863), so the mismatch concerns location, not just mask size. `20150727082014Th.jpeg` also has zero overlap, with one versus two instances. These are both two-drawing images.

The next severe examples include `20121006063534Lh.jpeg` (five versus two instances, IoU 0.081) and `20160225173314Mh.jpeg` (three versus eight, IoU 0.095). In the overlays, entire cyan or magenta regions have no counterpart. The image alone does not establish which annotator is correct or whether one annotation set was intended to be exhaustive.

![Four lowest-agreement images](worst_examples.png)

**Small and uncertain instances deserve priority.** Across 7,999 directional instance-versus-other-drawing comparisons (4,993 distinct annotation IDs), 17.8% have zero pixel overlap with any instance in the other drawing. An instance on a three-drawing image appears in two such comparisons. This is evidence of absent support, not a verified omission/error rate.

| Instance area | Comparisons | Counterpart IoU > 0.50 | Less than 10% of its area supported by the other drawing |
|---|---:|---:|---:|
| 100–499 pixels | 1,062 | 34.9% | 41.3% |
| 500–1,999 pixels | 4,257 | 54.2% | 18.1% |
| 2,000–9,999 pixels | 2,435 | 60.0% | 8.1% |
| 10,000+ pixels | 240 | 62.1% | 5.0% |

Only five comparisons involve an instance below 100 pixels; that bin is too small to interpret. “Counterpart” in this table means best overlap with an individual instance, while support can come from the whole other drawing.

Instances labeled **Unidentifiable** have less than 10% support in 30.0% of comparisons, versus 12.0% for Left and 10.3% for Right. Their counterpart match rate is also lower: 43.5%, versus 57.7% and 60.6%. These categories describe the dataset's chirality labels; Unidentifiable is not an explicit confidence score for filament presence. Size, category, and position are correlated possibilities, and this EDA does not isolate their causal contributions.

A rough position diagnostic also finds more disagreement near the limb: 43.1% of instances at estimated radius 0.8–1.0R have less than 10% support, versus 14.2% inside 0.5R. This uses bounding-box centers, image center (1024,1024), and an approximate radius of 950 pixels; it is exploratory, not a fitted solar geometry measurement.

**Splitting and grouping differ too.** In 32.3% of annotation pairs, at least one instance has a meaningful overlap relation with multiple instances in the other drawing. Here a relation requires at least 20 intersecting pixels and at least 10% of the smaller instance's area. This is a permissive flag for manual review, not a confirmed split/merge error rate. It affects 3.1% of directional instance comparisons. The visible examples include a continuous chain represented by one annotation in one drawing and multiple pieces in the other.

![Examples with multiple overlap relations](split_merge_examples.png)

**A simple registration shift is unlikely to explain the severe cases.** On the lowest-IoU pair from each of the 30 worst images, a coarse translation search within ±32 native pixels followed by integer refinement improves mean IoU only from 0.160 to 0.164. The median gain is 0.0013; the maximum is 0.0203. This checks global translation only and does not exclude larger shifts, local deformations, or rare individual data errors.

The metadata checks found consistent dimensions, timestamps, and source URLs within repeated images, no missing JPEGs, no duplicate drawing or annotation IDs, no orphan annotation references, and no empty drawing records. All 1,154 records declare 2048 × 2048 dimensions. The new IoU values exactly reproduce all 44 pairs in the previous smaller audit. Metric identities, pair uniqueness, and increasing coverage with increasing tolerance were checked.

**Implications for training and evaluation.** `pipeline/cache.py` builds a target per drawing and `pipeline/train.py` samples those drawings separately. A disputed location can therefore be foreground in one target and background in another target for identical source pixels. This explains an inherent ambiguity in the supervision; it does not prove the observed model errors are all due to annotations. Likewise, an apparent false positive against one drawing can be supported by another. Human agreement is useful context for model scores, but the numbers here are not a hard upper bound on model performance.

I recommend the following next steps:

1. Review the zero-overlap examples and then the lowest-IoU image pairs in [review_queue.csv](review_queue.csv). Decide whether every drawing is intended to exhaustively label every visible filament. Establish this before calling unmatched regions mistakes.
2. Establish a rule for filament extent, width, and splitting at gaps. Adjudicate a small, representative training-only sample with the original images and every available drawing visible.
3. For a training experiment, treat disputed regions as uncertainty: compare soft vote targets or a reduced/ignored loss on disagreement pixels against the current per-drawing targets. Two drawings alone cannot break a tie. A three-drawing majority is a candidate, not verified ground truth. Associate instances across drawings before attempting instance-level consensus.
4. Keep the existing evaluation protocol for comparability, and add per-drawing scores plus human agreement and diagnostic tolerant overlap. A raw union of all drawings includes every disputed positive and can merge instances; adopting it silently would change the task.
5. Keep dataset splits grouped by source filename. Select any ambiguity-handling policy on training/development data before a new frozen evaluation.

Further outputs: [pair metrics](pairs.csv), [image metrics](per_frame.csv), [instance metrics](instances.csv), [machine-readable summary](summary.json), [translation diagnostic](offset_check_worst30.csv), and [middle/well-agreeing examples](typical_and_best.png). The galleries deliberately include severe cases; use the full distribution in the overview to judge their prevalence.
