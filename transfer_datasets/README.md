> Archived 21 November 2026: source non-solar datasets, synthetic caches, predictions and discarded experiment weights were deleted at the user's request. Reports and figures remain. See [lessons and final training results](LESSONS_LEARNED.md) and [cleanup manifest](cleanup_manifest.json). The best 16/16 solar-only baseline remains in MOAB/crackvision12k_transfer_16_16_30pct_20261121/baseline/best_model.pth. References below describe the historical experiment.

# Retinal vessels, plant roots and DeepCrack: frozen solar-model transfer

100 distinct random image/mask pairs per dataset, seed 42; 600 variant-image evaluations. The existing Nightmare Spell base 50/50 UNet3+ checkpoint was used unchanged. No training, no Filament-Unet model or dataset.

| Dataset | Plain pixel IoU | Texture pixel IoU | Plain PQ proxy | Texture PQ proxy |
| --- | ---: | ---: | ---: | ---: |
| FIVES retinal vessels, official test split | 1.607% | 1.427% | 0.000000 | 0.000000 |
| PlantRootSeg peanut/switchgrass author-hosted subset | 3.345% | 3.123% | 0.005134 | 0.005195 |
| DeepCrack | 6.727% | 6.007% | 0.002799 | 0.005780 |

## Samples and provenance

- Retinal: 100 random pairs from the 200-image FIVES test split. Original dataset: https://doi.org/10.1038/s41597-022-01564-3 ; https://figshare.com/articles/dataset/19688169 . Mirror: https://huggingface.co/datasets/tyluan/FIVES . Downloaded Parquet SHA-256 verified against the repository LFS record. CC BY 4.0.
- Plant roots: 100 random pairs from 207 distinct peanut/switchgrass pairs in the original authors' public PlantRootSeg subset: https://github.com/GatorSense/PlantRootSeg . Xu et al. (2020), doi:10.1016/j.compag.2020.105466. Exact image and mask Git blob hashes verified; pinned commit and source paths in plantroots/pairs.json.
- DeepCrack: 100 random pairs from all 537 original train/test pairs. Source: https://github.com/yhlleo/DeepCrack ; Liu et al. (2019), doi:10.1016/j.neucom.2019.01.036. Original authors restrict use to non-commercial research and educational purposes.

## Fixed processing and metrics

EXIF correction, grayscale L, bilinear whole-image resize to 256x256, /255, probability >=0.5, no minimum-area filtering, TTA, inversion, bridging, router or ranker. Ground truth is thresholded at original resolution and resized with nearest neighbor. All sampled masks remain nonempty after resizing. Opaque alpha channels in binary root masks are discarded only after verifying every alpha value is 255.

Solar texture uses the same previously calibrated power spectrum and 6.3433 gray-level RMS, with seed 20261120 + sample index.

Pixel IoU pools TP/FP/FN across 100 images. These datasets have semantic masks without separate instance IDs. PQ is a proxy: each 8-connected foreground component is an instance and the solar competition organizer-compatible all-pairs IoU >0.5 scorer is applied. Whole-image downsampling fragments thin masks, especially retinal vessels; this makes proxy PQ sensitive to preprocessing. These are not official retinal, root or crack benchmark scores.

Independent checks recomputed all pixel counts from 600 saved prediction/GT pairs. Every per-image component TP/FP/FN count was checked using direct integer intersections. One root/noise pixel was exactly probability 0.5; pixel scoring was reconciled to >=0.5 to match existing instance postprocessing.

## Root dataset correction

DeepRootLab was excluded after inspection showed sparse red foreground and green background correction strokes on transparent unlabelled regions, rather than complete masks. Using them as full ground truth would yield invalid IoU/PQ. Complete binary PlantRootSeg masks were used instead. RootNav was not used because its repository example set contains only 20 image/RSML pairs.

## Files

comparison.csv and summary.json contain pooled results. Each dataset contains pairs.json and base50_100_seed42/ with the model/preprocessing manifest, per-image CSV, inputs, ground truth, probabilities, predicted labels and verification. No downloaded pretrained model from any external dataset was used.
