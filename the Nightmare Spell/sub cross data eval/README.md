# Manuscript evaluations

Run these commands from the repository root with the Nightmare environment active. The [paper evaluation bundle](../Image%20and%20Vision%20Computing/evaluation_data.zip) contains the original scoring records. These scripts regenerate predictions and write their outputs under the local `runtime/` directory.

## SWEFil transfer and stage ablation

Place the SWEFil release at revision `bc818c69a79266ad0fa91a539359485af57967cf` in `transfer_datasets/swefil/download/`. Keep the `train.json`, `test.json`, and the paths under `images/` referenced by those annotations. The [observation audit](../../transfer_datasets/swefil/observations.csv) defines the 47 observations more than 90 days away from MAGFiLO train and test observations. The archived comparison uses original imagery and images mapped to the pooled intensity CDF of the 180 MAGFiLO test frames.

Run the Nightmare transfer comparison and stage ablation with the models from this repository:

```powershell
python "the Nightmare Spell/sub cross data eval/evaluate.py" --run full --model nightmare
python "the Nightmare Spell/sub cross data eval/stage_ablation.py"
```

The ablation tests eight raw/mapped combinations at the router, SPINE and segmentation, and the candidate ranker. It reads the predictions from the full SWEFil comparison to check the all-original and all-mapped endpoints.

To include the published YOLO26x baseline, install `ultralytics==8.4.214` and place [Abderrahim's solar-filament-tta checkout](https://github.com/abder111/solar-filament-tta) at revision `6a8124502365b093e218e70d3b49931acbe0910a` in `competition submission/models/abder111-solar-filament-tta/`. Fetch its Git LFS weight `models/yolo26x-seg-solar-filament-2048-1109.pt`. Run the comparison with `--model both`. The evaluation uses eight views from a single YOLO26x checkpoint, sets the confidence cutoff using 18 MAGFiLO images and the published detection density, and applies that cutoff to both SWEFil conditions.

## MAGFiLO four-view pixel vote

With the MAGFiLO test images and `test_annotations.json` created by the [primary evaluator](../README.md#evaluate-on-magfilo), run:

```powershell
python "the Nightmare Spell/sub cross data eval/nightmare_consensus_pilot.py" --full
```

The four native-scale orientations produce aligned masks with frozen-ranker utilities. Each cluster holds at most one mask per view at IoU above 0.4. Utility-weighted pixel voting produces the outline. Both variants use the original orientation's total mask budget across the 180 observations.
