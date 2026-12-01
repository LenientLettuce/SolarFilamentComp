"""Run the Second Nightmare notebook's two size-band trainers on SPINE frames."""

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from continue_nightmare import SPELL, subprocess_stage, write_json


def finish_base_if_requested(checkpoint):
    base_dir = checkpoint.parent
    schedule = base_dir.parent / "base_schedule.json"
    if not schedule.is_file():
        return
    minimum = json.loads(schedule.read_text(encoding="utf-8"))["minimum_completed_epochs"]
    print(f"Before experts: enforcing a minimum of {minimum} completed base epochs.", flush=True)
    subprocess_stage(SPELL / "continue_nightmare.py", base_dir,
                     "--base-worker", base_dir / "last_model.pth",
                     "--minimum-completed-epochs", minimum, env=os.environ.copy())


def notebook_sources():
    notebook = json.loads((SPELL / "Second Nightmare.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if source.startswith("PIPELINE_SOURCES ="):
            assignment, = ast.parse(source).body
            return ast.literal_eval(assignment.value)
    raise ValueError("Missing bundled Second Nightmare training code.")


def add_expert_resume(code):
    replacements = {
        '    p.add_argument("--base-checkpoint", type=Path, required=True)':
            '    p.add_argument("--base-checkpoint", type=Path, required=True)\n'
            '    p.add_argument("--resume-expert", type=Path)',
        '    del checkpoint\n    raw_model = raw_model.to':
            '''    del checkpoint
    resumed = None
    first_epoch = 1
    if args.resume_expert:
        resumed = torch.load(args.resume_expert, map_location="cpu", weights_only=True)
        if (resumed["expert"] != args.expert or resumed["base_checkpoint"] != str(args.base_checkpoint)
                or resumed["split"] != split or resumed["max_training_minutes"] != 120):
            raise ValueError("Continuation requires this expert's two-hour checkpoint.")
        raw_model.load_state_dict(resumed["model_state_dict"], strict=True)
        first_epoch = resumed["epoch"] + 1
        torch.manual_seed(args.seed + first_epoch - 1)
    raw_model = raw_model.to''',
        '    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")':
            '''    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    if resumed is not None:
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scaler.load_state_dict(resumed["scaler_state_dict"])
        print(f"Restored {args.expert} optimizer and scaler at epoch {first_epoch - 1}.", flush=True)
        del resumed''',
        '    epochs = count(1) if args.epochs is None else range(1, args.epochs + 1)':
            '    epochs = (count(first_epoch) if args.epochs is None\n'
            '              else range(first_epoch, first_epoch + args.epochs))',
        'epoch == 1': 'epoch == first_epoch',
        '"base_checkpoint": str(args.base_checkpoint), "base_epoch": base_epoch,':
            '"base_checkpoint": str(args.base_checkpoint), "base_epoch": base_epoch,\n'
            '            "resumed_from": str(args.resume_expert) if args.resume_expert else None,',
        '"train_metrics": train_metrics, "val_metrics": val_metrics,':
            '"train_metrics": train_metrics, "val_metrics": val_metrics,\n'
            '                                   "optimizer_state_dict": optimizer.state_dict(),\n'
            '                                   "scaler_state_dict": scaler.state_dict(),',
    }
    for original, updated in replacements.items():
        if original not in code:
            raise ValueError(f"Expected Second Nightmare trainer code is missing: {original}")
        code = code.replace(original, updated)
    return code


def materialize_source(root):
    sources = notebook_sources()
    data = sources["data.py"]
    data = data.replace(
        'TRAIN_IMAGES = DATASET_ROOT / "train" / "train_images"',
        'TRAIN_IMAGES = Path(os.environ["FILAMENT_SPINE_IMAGES"])',
    )
    sources["data.py"] = data + '''

def frame_path(directory, name):
    return Path(directory) / f"{name}.png"
'''
    sources["cache.py"] = (sources["cache.py"]
                           .replace("drawings_by_file, load_gray", "drawings_by_file, frame_path, load_gray")
                           .replace("images_dir / source_file", "frame_path(images_dir, source_file)")
                           .replace("Path(images_dir) / name", "frame_path(images_dir, name)"))
    sources["train.py"] = (add_expert_resume(sources["train.py"])
                           .replace("torch.backends.cudnn.benchmark = True",
                                    "torch.backends.cudnn.benchmark = False")
                           .replace('meta = {"expert": args.expert,',
                                    'meta = {"spine_contrast": json.loads(os.environ["FILAMENT_SPINE_METADATA"]),\n'
                                    '            "expert": args.expert,'))
    package = root / "pipeline"
    package.mkdir(parents=True)
    for name, code in sources.items():
        (package / name).write_text(code, encoding="utf-8")


def train_stage(checkpoint, base, source, expert, directory, minutes, smoke, resume=None):
    architecture = {
        "--model": base["model_type"],
        "--base-ch": base["base_ch"],
        "--cat-ch": base["cat_channels"],
        "--levels": base["levels"],
        "--fusion-order": base["fusion_order"],
        "--batch-norm-backend": base["batch_norm_backend"],
    }
    print(f"Starting {expert} expert for {minutes} minutes from {resume or checkpoint}", flush=True)
    command = [sys.executable, "-u", "-m", "pipeline.train",
               "--expert", expert, "--base-checkpoint", str(checkpoint),
               "--out-dir", str(directory), "--max-training-minutes", str(minutes),
               "--batch-size", "24", "--num-workers", "0",
               "--annotation-policy", base["annotation_policy"], "--neg-ratio", "0.4",
               "--orientations-per-tile", "2", "--loss", "bce_soft_iou",
               "--bce-targets", "binary", "--lr", "0.0001", "--lr-schedule", "constant",
               "--seed", str(base["seed"]), "--no-compile", "--fused-adam", "--no-ddp",
               "--deep-supervision" if base["deep_supervision"] else "--no-deep-supervision"]
    for flag, value in architecture.items():
        command.extend([flag, str(value)])
    if resume is not None:
        command.extend(["--resume-expert", str(resume)])
    if smoke:
        command.extend(["--epochs", "1", "--max-batches", "2"])
    subprocess.run(command, cwd=source, check=True)
    best_path = directory / "best_model.pth"
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    if not best["train_metrics"]["optimizer_steps"]:
        raise RuntimeError(f"{expert} expert checkpoint has no successful optimizer steps.")
    return {
        "epoch": best["epoch"], "val_iou": best["val_iou"],
        "global_iou": best["val_metrics"]["global_iou"],
        "val_tiles": best["val_metrics"]["tiles"], "best_checkpoint": str(best_path),
    }


def train_experts(checkpoint, out, smoke):
    base = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if base["spine_contrast"] != json.loads(os.environ["FILAMENT_SPINE_METADATA"]):
        raise ValueError("Expert SPINE preprocessing must match the base checkpoint.")
    source = out / ".pipeline_code"
    materialize_source(source)
    results = {}
    experts = ("small", "large")
    for expert in experts:
        initial = train_stage(checkpoint, base, source, expert, out / expert / "first_2h", 120, smoke)
        results[expert] = {"first_2h": initial, "best_checkpoint": initial["best_checkpoint"]}
        write_json(out / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not args.smoke:
        finish_base_if_requested(checkpoint)
    train_experts(checkpoint, args.out.resolve(), args.smoke)
