"""Run the production evaluator and retain comparable checkpoint cohorts."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from pipeline import evaluate, report
from pipeline.data import load_coco, load_or_make_split
from pipeline.predict import DEFAULT_POSTPROCESS, probability_to_instances


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    output = ROOT / "Best_Image" / "evaluation_new_full_20261031"
    output.mkdir(exist_ok=True)
    split = load_or_make_split(load_coco())
    rows = []
    original_diagnostics = report.validation_diagnostics
    for folder in ["baseline mode", "Experitmental model"]:
        checkpoint_path = ROOT / "Best_Image" / folder / "best_model.zip"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        old = json.loads((checkpoint_path.parent / "metrics.json").read_text())
        holdout = set(checkpoint["best_drawing_experiment"]["holdout_files"])
        tune = set(checkpoint["split"]["val"])
        training = set(checkpoint["split"]["train"])
        validation = set(split["val"])
        assert not validation & training
        assert holdout <= validation and tune <= validation
        out = output / folder
        out.mkdir(exist_ok=True)
        write_json(out / "provenance.json", {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "old_metrics": old,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "full_validation": sorted(validation),
            "original_holdout": sorted(holdout),
            "checkpoint_tuning": sorted(tune),
            "validation_excluding_checkpoint_tuning": sorted(validation - tune),
            "additional_validation": sorted(validation - tune - holdout),
            "note": "No retraining. Full validation postprocessing is tuned and scored on the same 106 files; original holdout scores at old settings and fixed production preset avoid new postprocessing tuning on those files.",
        })

        def diagnostics(prob_maps, gt, predictions, post, *args, **kwargs):
            scopes = {
                "full_validation": validation,
                "original_holdout": holdout,
                "validation_excluding_checkpoint_tuning": validation - tune,
                "additional_validation": validation - tune - holdout,
            }
            settings = {
                "new_full_validation_tuned": {k: post[k] for k in ["threshold", "min_area", "close_px", "bridge"]},
                "new_fixed_production_preset": dict(DEFAULT_POSTPROCESS),
                "old_output_settings_new_inference": {k: old[k] for k in ["threshold", "min_area", "close_px"]},
            }
            per_drawing = []
            for setting, config in settings.items():
                preds = predictions if setting == "new_full_validation_tuned" else {
                    name: [evaluate.encode(mask) for mask in probability_to_instances(prob, **config)]
                    for name, prob in prob_maps.items()
                }
                for scope, files in scopes.items():
                    scoped_gt = {name: gt[name] for name in sorted(files)}
                    result = evaluate.score(preds, scoped_gt)
                    result.pop("matched_ious")
                    rows.append({"model": folder, "settings": setting, "scope": scope,
                                 "files": len(files), "drawings": sum(map(len, scoped_gt.values())),
                                 **result})
                for name, drawings in gt.items():
                    for index, drawing in enumerate(drawings):
                        result = evaluate.score_drawing(drawing, preds[name])
                        ious = result.pop("ious")
                        per_drawing.append({"settings": setting, "file_name": name,
                                            "drawing_index": index, "sum_iou": sum(ious), **result})
            pd.DataFrame(per_drawing).to_csv(out / "instance_per_drawing.csv", index=False)
            pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
            write_json(out / "comparison_settings.json", settings)
            return original_diagnostics(prob_maps, gt, predictions, post, *args, **kwargs)

        report.validation_diagnostics = diagnostics
        start = time.perf_counter()
        print(f"START {folder}: {len(validation)} validation files", flush=True)
        evaluate.main(["--checkpoint", str(checkpoint_path), "--out-dir", str(out),
                       "--data-fraction", "1", "--seed", "42"])
        write_json(out / "runtime.json", {"seconds": time.perf_counter() - start})
        print(f"FINISHED {folder} in {time.perf_counter() - start:.1f}s", flush=True)
        torch.cuda.empty_cache()
    report.validation_diagnostics = original_diagnostics
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
