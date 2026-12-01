# Training supervision EDA

Keep the current instance-label policy and test distance-aware soft foreground targets on disputed pixels. This is a training ablation motivated by agreement with an independent drawing. The experiment measured label agreement and made no training or inference changes.

## Disagreement after the current policy

I used the 251 images with multiple drawings in the repository's 601-image fitting split. For each image, I rasterized the foreground of each drawing at native resolution and applied the current `ratio2-one-to-one-3px-v2` policy in memory. A pixel is disputed when at least one drawing marks it as foreground and another marks it as background. The denominator is the union of foreground across drawings at the corresponding stage.

| Training masks | Foreground union pixels | Disputed pixels | Disputed share |
|---|---:|---:|---:|
| Original | 5,718,707 | 3,467,642 | 60.6% |
| Current policy | 5,318,851 | 2,848,509 | 53.6% |

The policy reduces the absolute disputed pixel count by 17.9%. Positive crops from different drawings of the same frame can still give conflicting targets for the same image pixels. The existing negative-tile eligibility check already excludes crops containing foreground from any original drawing.

## What an independent third drawing supports

On the 128 fitting images with three drawings, I held out each original drawing in turn and used the other two to define the pixel groups. I used original masks so the current annotation policy could not pass information from the reference drawing into the two input masks. A near disagreement is a pixel marked by exactly one input drawing that lies within three native pixels of foreground in the other drawing. Distance is Euclidean.

| Agreement between the two input drawings | Pixel comparisons | Foreground in the third drawing |
|---|---:|---:|
| Both mark the pixel | 3,661,979 | 80.8% |
| One marks it, within 3 pixels of the other mask | 1,323,772 | 47.2% |
| One marks it, farther than 3 pixels from the other mask | 3,048,188 | 25.5% |

About 70% of the disputed pixel comparisons are in the farther group. Across the three rotations, 25.4% of the reference foreground was outside both input masks. That includes contour differences and potentially missed structures. The test does not adjudicate which drawing is correct.

Five-fold cross-fitting by image kept all three rotations of an image in the same fold. On disputed pixels, the Brier score was 0.250 for a fixed 0.5 target, 0.218 for one fitted probability, and 0.208 for separate fitted near and far probabilities. Lower is better. The gain over one fitted probability was 0.0098. A paired bootstrap over images using the fixed out-of-fold predictions gave a 95% interval of 0.0073–0.0123. All scores pool pixels, so larger annotated regions contribute more.

## Training comparison

1. Use the current hard targets as the control. In the first ablation, keep the same 2× instance policy, crop coordinates, sampling, and Soft IoU loss. Test soft targets in the BCE term for pixels still disputed after harmonization on two-drawing images. Use about 0.47 for near disagreements and 0.26 for farther ones, with hard targets elsewhere. These values are starting points transferred from original three-drawing images. Their usefulness on harmonized two-drawing targets needs validation.
2. Compare full-image PQ against every original validation drawing using the same post-processing and checkpoint budget. Track matched IoU and false negatives by filament area. A separate size-sampling experiment should follow only if the misses persist under the same inference settings. The older saved checkpoint audit missed 97 of 113 instances in the 200–399 px bin with a 475 px prediction-area cutoff, so that result cannot isolate a training-data problem.

## Reproduce

Run from the repository root:

```powershell
.venv/Scripts/python.exe -B -m eda.training_supervision.analyze
```

The script writes `policy_disagreement_by_image.csv` and `third_drawing_by_image.csv`. It uses the competition training JSON and the repository's fitting split. The third-drawing result evaluates pixel targets directly. Training and held-out full-image PQ are needed to measure a model improvement.
