# Spine-guided grayscale contrast

The standalone SPINE command uses **32 px maximum growth** on native 2048 × 2048 GONG Hα grayscale images. Active Nightmare inference uses 32, 8, and 48 px for its base, small, and large segmenters. The spine detector proposes where to enhance the image. The output is an 8-bit grayscale frame suitable for use as a model input.

## Run it

From the repository root, run the preprocessing command with an input JPEG and a separate output PNG.

    .\.venv\Scripts\python.exe 'the Nightmare Spell/spine_contrast.py' --image 'path/to/frame.jpeg' --output 'path/to/frame_contrast.png'

The command defaults to [the epoch-42 spine checkpoint](spine_proposal_run_005/spine_proposal.pth). Code that already loads that model can call `enhance_spine_contrast(image, model, device)` in [spine_contrast.py](spine_contrast.py). Run this standalone preprocessing step to prepare enhanced grayscale images for segmentation experiments.

## Settings and processing

| Setting | Value |
|---|---|
| Spine checkpoint | Run 005, epoch 42, trained on 601 MAGFiLO images |
| Spine model inputs | Raw grayscale and the model's original normalized local-contrast channel at 1024 × 1024 |
| Seed threshold | 0.002 |
| Growth threshold | 0.0000005 |
| Maximum growth | 32 native pixels from each seed |
| Limb correction | Radial median profile, strength 1.45, gain clipped to 0.67–1.50 |
| Gaussian denoising | σ = 1.8 native pixels |
| Local dark contrast | Positive difference between a σ = 11 background blur and the denoised image |
| Darkening | Subtract 3 + 1.35 × local dark contrast, with a 2.5 px inward feather |

The spine model runs on the original frame and averages direct and horizontal-flip predictions. Its heatmap is resized to native resolution before extracting 8-connected seeds. Each seed grows independently within the 32 px limit to pixels above the growth threshold. The proposals can overlap. The contrast step uses their union, so overlap applies the adjustment once.

The grayscale branch fits the solar limb, corrects the radial brightness profile, and smooths fine texture. Proposal-guided darkening is restricted to the disk interior, about 20 px inside the fitted limb. The current 32 px default lives in [spine_proposal.py](spine_proposal.py). The archived epoch-42 checkpoint still records 128 px in its metadata from the earlier coverage experiment. The preprocessing command uses the current 32 px setting.

## Why 32 px

Global contrast amplified solar texture as well as filaments in the frozen base-model experiments. Dark-ridge and filled-component previews made the enhancement more selective. The spine detector then gave us a learned guide for where to apply it. Broad proposal growth recovered more annotated filament pixels, but the grayscale previews showed that it also darkened a wider band of texture around them.

| Growth limit | Annotated filament pixels eligible for darkening | Solar disk eligible for darkening |
|---|---:|---:|
| **32 px** | **97.64%** | **8.79%** |
| 64 px | 98.94% | 17.73% |
| 128 px | 99.59% | 35.64% |

These figures pool annotated filament-mask pixels over the 106 validation frames with the same near-limb exclusion. At 32 px, the mask covers 2,547,624 of 2,609,197 annotated filament pixels while affecting about half the disk area of the 64 px setting.

[32 px validation report](preprocessing_validation/epoch42_growth_pixel_coverage_32.json) · [64 and 128 px validation report](preprocessing_validation/epoch42_growth_pixel_coverage.json) · [Paper coverage record](preprocessing_validation/epoch42_growth_32_16_8_small_filament_coverage.json)
