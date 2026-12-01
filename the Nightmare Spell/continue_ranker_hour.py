"""Continue the five selected SPINE rankers for a fixed per-member time budget."""

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "standalone ranker 2x"))

from finetune_spine_ranker import FROZEN, OUTPUT as ORIGINAL, TUNING, load_record
from pipeline.evaluate import METRIC, ground_truth, score
from pipeline.data import TRAIN_IMAGES, load_coco, load_gray
from MOAB.routing_backend import sha256
from MOAB.storage import read_json, save_torch, write_json
from MOAB.validation_report import compact
from spine_nightmare import BUNDLE
from train2x import (DoubleRanker, Ensemble, calibration_sweep,
                     file_averaged_checkpoint_loss, pack, rank_loss,
                     within_image_pairs)
from ranker2x import expert_candidates, frame


OUTPUT = BUNDLE / "ranker_continuation_1h"


def timed_member(member, manifest, digest, x, y, image_ids, vx, vy, spans,
                 selected_state, seconds, output_dir):
    """Train complete epochs until the wall-clock budget expires."""
    torch.manual_seed(manifest["seed"] + member)
    model = DoubleRanker(x.mean(0), x.std(0, unbiased=False).clamp_min(.02))
    model.load_state_dict(selected_state, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.03)
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    updates = 0
    start = time.monotonic()
    epoch = 0

    while True:
        epoch += 1
        model.train()
        losses = []
        epoch_updates = 0
        for indexes in torch.randperm(len(x)).split(512):
            pairs = within_image_pairs(image_ids[indexes])
            loss = rank_loss(model(x[indexes]), y[indexes], pairs)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite fitting loss for member {member + 1}, epoch {epoch}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            losses.append(loss.item())
            epoch_updates += 1
        updates += epoch_updates

        checkpoint_loss = file_averaged_checkpoint_loss(model, vx, vy, spans)
        improved = checkpoint_loss < best_loss - 1e-5
        if improved:
            best_loss = checkpoint_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            save_torch(output_dir / f"member_{member + 1}.pth", best_state)
        row = dict(member=member + 1, epoch=epoch,
                   fitting_loss=float(np.mean(losses)), checkpoint_loss=checkpoint_loss,
                   best_epoch=best_epoch, best_checkpoint_loss=best_loss,
                   epoch_updates=epoch_updates, cumulative_updates=updates,
                   elapsed_seconds=time.monotonic() - start)
        history.append(row)
        write_json(output_dir / f"member_{member + 1}_history.json", history)
        write_json(output_dir / "progress.json", dict(stage="training", active_member=member + 1,
                    total_members=5, member_epoch=epoch, member_updates=updates,
                    member_elapsed_seconds=row["elapsed_seconds"], member_budget_seconds=seconds,
                    completed_members=member, best_epochs=[None] * member + [best_epoch]))
        print(f"Member {member + 1}/5 epoch {epoch}: fitting {row['fitting_loss']:.6f}; "
              f"checkpoint {checkpoint_loss:.6f}; best epoch {best_epoch}; "
              f"updates {updates}; elapsed {row['elapsed_seconds']:.1f}s", flush=True)
        # Check only after a complete epoch and its checkpoint validation.
        if row["elapsed_seconds"] >= seconds:
            break

    if best_state is None:
        raise RuntimeError(f"Member {member + 1} produced no selected checkpoint.")
    save_torch(output_dir / f"member_{member + 1}_selected.pth", best_state)
    return dict(model=best_state, best_epoch=best_epoch, trained_epochs=epoch,
                checkpoint_loss=best_loss, updates=updates, history=history)


def smoke_test():
    torch.set_num_threads(2)
    rng = np.random.default_rng(19)
    x = torch.from_numpy(rng.normal(size=(96, 85)).astype(np.float32))
    y_array = np.zeros((96, 2), dtype=np.float32)
    y_array[:, 0] = (rng.random(96) > .55).astype(np.float32)
    y_array[:, 1] = rng.random(96).astype(np.float32)
    y = torch.from_numpy(y_array)
    image_ids = torch.from_numpy(np.repeat(np.arange(8), 12))
    vx, vy = x[:24], y[:24]
    spans = [("smoke_a", 0, 12), ("smoke_b", 12, 24)]
    initial = DoubleRanker(x.mean(0), x.std(0, unbiased=False).clamp_min(.02)).state_dict()
    manifest = {"seed": 19}
    with tempfile.TemporaryDirectory(prefix="ranker_hour_smoke_") as temp:
        result = timed_member(0, manifest, "timer-smoke", x, y, image_ids, vx, vy,
                              spans, initial, .15, Path(temp))
        if result["trained_epochs"] < 1 or result["updates"] < 1:
            raise RuntimeError("Timer smoke test did not finish a complete optimizer epoch.")
    print(json.dumps({"timer_smoke": "passed", "epochs": result["trained_epochs"],
                      "updates": result["updates"], "checkpoint": result["checkpoint_loss"]}),
          flush=True)


def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    original_ranker = ORIGINAL / "ranker.pth"
    previous = torch.load(original_ranker, map_location="cpu", weights_only=True)
    manifest = read_json(ORIGINAL / "manifest.json")
    records_dir = ORIGINAL / "training_records"
    expected_records = sum(len(manifest[k]) for k in
                           ("fitting_files", "checkpoint_files", "calibration_files"))
    if len(list(records_dir.glob("*.json.gz"))) != expected_records:
        raise ValueError(f"Expected {expected_records} fresh records under {records_dir}.")
    groups = [manifest[key] for key in
              ("fitting_files", "checkpoint_files", "calibration_files", "validation_files")]
    if list(map(len, groups)) != [500, 50, 51, 106]:
        raise ValueError("Ranker manifest does not contain the required 500/50/51/106 cohorts.")
    if len(set().union(*map(set, groups))) != sum(map(len, groups)):
        raise ValueError("Ranker cohorts overlap.")

    OUTPUT.mkdir(parents=True, exist_ok=False)
    continuation = dict(manifest)
    continuation["continuation"] = dict(source_ranker_sha256=sha256(original_ranker),
        member_seconds=args.member_seconds, optimizer="fresh AdamW per member, lr=0.0002, weight_decay=0.03",
        timer="complete fitting epoch plus file-averaged 50-image checkpoint evaluation; stop after epoch")
    write_json(OUTPUT / "manifest.json", continuation)
    digest = sha256(OUTPUT / "manifest.json")

    print("Loading the existing 500 fitting and 50 checkpoint candidate records.", flush=True)
    records = {name: load_record(records_dir, name)
               for name in manifest["fitting_files"] + manifest["checkpoint_files"]}
    x, y, image_ids, _, fitting_nonempty = pack(records, manifest["fitting_files"])
    vx, vy, _, spans, checkpoint_nonempty = pack(records, manifest["checkpoint_files"])
    del records
    print(f"Loaded {len(x)} fitting and {len(vx)} checkpoint hypotheses; "
          f"{len(fitting_nonempty)} fitting and {len(checkpoint_nonempty)} checkpoint images have candidates.",
          flush=True)

    members = []
    for index, state in enumerate(previous["models"]):
        print(f"Starting member {index + 1}/5 with its selected checkpoint; new optimizer.", flush=True)
        member = timed_member(index, continuation, digest, x, y, image_ids, vx, vy, spans,
                              state, args.member_seconds, OUTPUT)
        members.append(member)
        write_json(OUTPUT / "member_summary.json", [dict(member=i + 1,
                    best_epoch=m["best_epoch"], trained_epochs=m["trained_epochs"],
                    checkpoint_loss=m["checkpoint_loss"], updates=m["updates"])
                    for i, m in enumerate(members)])

    saved = dict(models=[member["model"] for member in members],
        best_epochs=[member["best_epoch"] for member in members],
        trained_epochs=[member["trained_epochs"] for member in members],
        update_counts=[member["updates"] for member in members],
        manifest_sha256=digest, dependencies=continuation["dependencies"],
        optimizer_note="Fresh AdamW state per member; original run's selected weights were retained, optimizer state was not reused.")
    ensemble = Ensemble(saved)
    print("Training timer completed for all five members; calibrating selector on 51 calibration images.",
          flush=True)
    winner, sweep = calibration_sweep(ensemble, continuation,
                    lambda name: load_record(records_dir, name), OUTPUT)
    saved["config"] = {key: winner[key] for key in ("cutoff", "edit_margin")}
    save_torch(OUTPUT / "ranker.pth", saved)
    write_json(OUTPUT / "selection.json", dict(config=saved["config"], calibration=winner,
                sweep=sweep, member_summaries=[dict(member=i + 1,
                    best_epoch=m["best_epoch"], trained_epochs=m["trained_epochs"],
                    checkpoint_loss=m["checkpoint_loss"], updates=m["updates"])
                    for i, m in enumerate(members)],
                source_ranker_sha256=continuation["continuation"]["source_ranker_sha256"]))

    validation = manifest["validation_files"]
    predictions = {}
    for index, name in enumerate(validation, 1):
        raw = load_gray(TRAIN_IMAGES / name)
        maps = np.load(FROZEN / "maps" / f"{name}.npy")
        candidates, features = expert_candidates(raw, maps, continuation)
        ranked = frame(candidates, ensemble.utility(candidates, features), continuation)
        predictions[name] = [mask for mask, _ in ranked.select(**saved["config"])]
        if index % 10 == 0 or index == len(validation):
            print(f"Continuation full-frame evaluation {index}/{len(validation)}", flush=True)
    truth = ground_truth(load_coco(), validation)
    eval_names = read_json(TUNING / "provenance.json")["evaluation"]
    evaluation_truth = {name: truth[name] for name in eval_names}
    full = compact(score(predictions, truth))
    heldout = compact(score(predictions, evaluation_truth))
    write_json(OUTPUT / "metrics.json", dict(metric=METRIC, validation_frames=len(truth),
        full_frame=full, evaluation_frames=len(evaluation_truth), evaluation=heldout,
        best_epochs=saved["best_epochs"], trained_epochs=saved["trained_epochs"],
        update_counts=saved["update_counts"], optimizer_note=saved["optimizer_note"]))
    write_json(OUTPUT / "progress.json", dict(stage="complete", full_frame_pq=full["pq"],
                held_out_pq=heldout["pq"], best_epochs=saved["best_epochs"],
                trained_epochs=saved["trained_epochs"], update_counts=saved["update_counts"]))
    print(f"CONTINUATION COMPLETE full PQ {full['pq']:.6f}; "
          f"held-out PQ {heldout['pq']:.6f}; best epochs {saved['best_epochs']}; "
          f"updates {saved['update_counts']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member-seconds", type=float, default=720.)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.member_seconds <= 0:
        raise ValueError("member-seconds must be positive.")
    if args.smoke_test:
        smoke_test()
    else:
        run(args)

