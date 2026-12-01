"""Summarize artifacts from evaluate_new_full.py without rerunning inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent / "evaluation_new_full_20261031"
MODELS = ["baseline mode", "Experitmental model"]


def main():
    table = pd.read_csv(OUTPUT / "comparison.csv")
    assert len(table) == 24
    lines = [
        "# Existing Best_Image checkpoints: new inference, full validation",
        "",
        "Evaluated 2026-10-31 using the current production pipeline. No retraining.",
        "Both models use all 106 filename-disjoint validation images (174 original annotator drawings), rather than the old 32-image holdout. None of these images occur in either checkpoint's training split.",
        "",
        "Inference: native 256-pixel crops, cleaned component selection (minimum 100 pixels, neighbor gap 12), seeded mode with up to 32 extra crops, original/horizontal/vertical TTA, Hann blending, stride 256, batch size 4, CUDA FP16 model inference with float32 probability maps. The checkpoints' recorded architecture, fusion order and BatchNorm settings are preserved.",
        "",
        "The unchanged pipeline sweep evaluates 250 combinations: thresholds 0.55/0.60/0.65/0.70/0.75, minimum areas 250/400/475/550/650, no closing, no bridges or bridges at low thresholds 0.25/0.30/0.40 and gaps 8/12/24. Both winners were verified against the independent COCO RLE scorer. These are the best settings within that grid.",
        "",
        "## Full validation, retuned postprocessing",
        "",
        "| Model | PQ | SQ | RQ | Instance precision | Instance recall | TP / FP / FN | Pixel Dice | Pixel IoU |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for model in MODELS:
        row = table[(table.model == model) & (table.settings == "new_full_validation_tuned") & (table.scope == "full_validation")].iloc[0]
        pixel = json.loads((OUTPUT / model / "diagnostics" / "pixel_metrics.json").read_text())["pixel_micro"]
        lines.append(f"| {model} | {row.pq:.6f} | {row.sq:.6f} | {row.rq:.6f} | {row.precision:.4%} | {row.recall:.4%} | {row.tp} / {row.fp} / {row.fn} | {pixel['dice']:.6f} | {pixel['iou']:.6f} |")
    lines += ["", "## Original 32-image holdout (53 drawings)", "",
              "| Model | Old pipeline, saved PQ | New inference, old output settings | New fixed production preset | New full-validation-tuned settings |",
              "|---|---:|---:|---:|---:|"]
    for model in MODELS:
        old = json.loads((OUTPUT.parent / model / "metrics.json").read_text())
        sub = table[(table.model == model) & (table.scope == "original_holdout")].set_index("settings")
        lines.append(f"| {model} | {old['pq']:.6f} | {sub.loc['old_output_settings_new_inference','pq']:.6f} | {sub.loc['new_fixed_production_preset','pq']:.6f} | {sub.loc['new_full_validation_tuned','pq']:.6f} |")
    lines += ["", "The fixed production preset uses threshold 0.65, minimum area 475, no closing, and bridges at low threshold 0.30 / gap 12 / initiating area 100 / radius 2 / search margin 20. The old-output-settings comparison keeps each model's saved threshold and area cutoff and disables bridges, while using new input cleanup, crops and inference.",
              "", "## Selected settings", "",
              "| Model | Threshold | Minimum area | Bridge low threshold | Bridge maximum gap | End-to-end evaluation minutes |",
              "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        post = json.loads((OUTPUT / model / "best_postprocess.json").read_text())
        runtime = json.loads((OUTPUT / model / "runtime.json").read_text())["seconds"]
        lines.append(f"| {model} | {post['threshold']} | {post['min_area']} | {post['bridge']['low_threshold']} | {post['bridge']['max_gap']} | {runtime/60:.2f} |")
    lines += ["", "## Interpretation and scope", "",
              "Full-validation results include 32 images used for checkpoint selection, the original 32-image holdout, and 42 additional validation images. comparison.csv also reports the 74-image cohort excluding checkpoint-selection images and the additional 42-image cohort separately.",
              "",
              "Postprocessing was optimized and measured on the same 106 validation images. Its scores are validation tuning results, not an untouched test estimate. The original-holdout scores using the fixed production preset or old output settings do not retune on that holdout. The full-data score cannot be directly interpreted as an improvement over the old 32-image score because the evaluated cohort differs.",
              "",
              "All data means data_fraction=1 for the pipeline's validation evaluation. Training images are excluded from performance estimates. Competition test images have no local ground truth and were not scored; no submission or retraining was requested.",
              "", "## Paired image bootstrap", "",
              "The following 95% intervals resample validation filenames, preserving all drawings per image (5,000 resamples, seed 42). They condition on the already selected settings and do not account for postprocessing selection uncertainty.", "",
              "| Settings | Baseline PQ 95% interval | Experimental PQ 95% interval | Experimental minus baseline 95% interval |",
              "|---|---|---|---|"]
    bootstrap = []
    for setting in ["new_full_validation_tuned", "new_fixed_production_preset"]:
        arrays = []
        for model in MODELS:
            frame = pd.read_csv(OUTPUT / model / "instance_per_drawing.csv")
            frame = frame[frame.settings == setting].groupby("file_name")[["sum_iou", "tp", "fp", "fn"]].sum().sort_index()
            arrays.append(frame.to_numpy())
        indices = np.random.default_rng(42).integers(0, 106, size=(5000, 106))
        sampled = []
        for array in arrays:
            totals = array[indices].sum(axis=1)
            sampled.append(totals[:, 0] / (totals[:, 1] + .5 * totals[:, 2] + .5 * totals[:, 3]))
        intervals = [np.quantile(values, [.025, .975]).tolist() for values in [*sampled, sampled[1] - sampled[0]]]
        bootstrap.append({"settings": setting, "baseline_ci": intervals[0], "experimental_ci": intervals[1], "experimental_minus_baseline_ci": intervals[2]})
        lines.append(f"| {setting} | " + " | ".join(f"[{lo:.6f}, {hi:.6f}]" for lo, hi in intervals) + " |")
    (OUTPUT / "bootstrap.json").write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")
    lines += ["", "## Artifacts", "",
              "comparison.csv contains all 24 model/settings/cohort combinations. Each model directory contains sweep.csv, best_postprocess.json, instance_metrics.json, matched_ious.csv, instance_per_drawing.csv, comparison_settings.json, provenance.json and diagnostics/ (pixel metrics, per-image tables and best/typical/worst prediction and error galleries).", "",
              "Reproduce from the repository root: .venv/Scripts/python.exe -u Best_Image/evaluate_new_full.py, then .venv/Scripts/python.exe Best_Image/summarize_new_full.py. Logs are in Best_Image/evaluation_new_full_20261031.log.", ""]
    (OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
