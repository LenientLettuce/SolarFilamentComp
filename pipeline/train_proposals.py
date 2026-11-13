"""Fit the auxiliary proposal models with a shared wall-clock budget."""

import argparse
import math
import os
import subprocess
import sys
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from pycocotools import mask as coco_mask

from pipeline.annotation_policy import prepare_training_annotations, rle
from pipeline.proposal_detector import data_for, detect, fit_detector
from pipeline.proposal_inference import proposal_inputs
from pipeline.proposal_metrics import Frame, overlaps
from pipeline.proposal_scorers import drawings_for, examples, features, fit, labels, train_stage
from pipeline.data import ANNOTATION_PATH, CACHE_DIR, OUTPUT_ROOT, PROJECT_ROOT, TRAIN_IMAGES, fraction_subset, load_coco, load_gray
from pipeline.models import load_checkpoint
from pipeline.proposal_training import ProposalTraining, orient_array
from pipeline.proposals import digest, mask_features, new_scorers
from pipeline.train import check_compile_support, ddp_backend


def check_time(deadline):
    if perf_counter() >= deadline:
        raise TimeoutError("The proposal training budget expired before every component could be fitted")


def scorer_views(names):
    """Generate native views first, then three distinct augmented views per frame."""
    rng = np.random.default_rng(2811)
    extra = rng.random((len(names), 7)).argsort(axis=1)[:, :3] + 1
    for name in names:
        yield name, 0
    for round_views in extra.T:
        yield from zip(names, round_views)


def oriented_masks(drawings, orientation):
    if not orientation:
        return drawings
    return [[coco_mask.encode(np.asfortranarray(orient_array(coco_mask.decode(mask), orientation)))
             for mask in drawing] for drawing in drawings]


def native_peaks(peaks, orientation, side):
    """Map augmented detector coordinates back to the original annotations."""
    mirror, turns = divmod(orientation, 4)
    native = peaks.copy()
    for _ in range(turns):
        native[:, 0], native[:, 1] = native[:, 1].copy(), side - 1 - native[:, 0]
    if mirror:
        native[:, 1] = side - 1 - native[:, 1]
    if turns % 2:
        native[:, [3, 4]] = native[:, [4, 3]]
    return native


def mask_examples(model, detector, names, device, deadline, coco):
    records = {im["file_name"]: im for im in coco["images"]}
    truth = {name: [[rle(ann, records[name]["height"], records[name]["width"]) for ann in drawing]
                    for drawing in drawings]
             for name, drawings in drawings_for(names, coco).items()}
    frames = []
    for name, orientation in scorer_views(names):
        if frames and perf_counter() >= deadline:
            break
        image = np.ascontiguousarray(orient_array(load_gray(TRAIN_IMAGES / name), orientation))
        info, _, _ = proposal_inputs(model, image, device, detector)
        bank = info.bank
        iou, sizes, areas = overlaps(bank, oriented_masks(truth[name], orientation), include_empty=True)
        frames.append(Frame(name, bank.areas, mask_features(info),
                            info.original, info.containment, info.sources, iou, sizes, areas))
        if len(frames) % 10 == 0:
            print(f"Mask scorer fitting views {len(frames)}/{4 * len(names)}", flush=True)
    data = examples(frames, max_source=7)
    if not len(data[0]):
        raise ValueError("No mask scorer examples")
    return data, len(frames)


def center_examples(detector, names, device, deadline, coco):
    truth = drawings_for(names, coco)
    x, y = [], []
    for name, orientation in scorer_views(names):
        if x and perf_counter() >= deadline:
            break
        image = np.ascontiguousarray(orient_array(load_gray(TRAIN_IMAGES / name), orientation))
        peaks, embedding = detect(detector, image, device, return_features=True)
        x.append(features(peaks, embedding.astype(np.float16).astype(np.float32)))
        y.append(labels(native_peaks(peaks, orientation, image.shape[0]), truth[name], include_empty=True))
        if len(x) % 100 == 0:
            print(f"Center scorer fitting views {len(x)}/{4 * len(names)}", flush=True)
    return (np.concatenate(x), np.concatenate(y)), len(x)


def train(checkpoint_path, out, minutes, device, *, runtime=None):
    runtime = runtime or ProposalTraining(device)
    started = perf_counter()
    # Rank zero prepares the cache and publishes the shared directory and clock.
    with ExitStack() as stack:
        scratch = None
        if runtime.rank == 0:
            if out.exists():
                raise FileExistsError(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            scratch = stack.enter_context(TemporaryDirectory(prefix="proposal_fit_", dir=out.parent.resolve()))
        if runtime.world > 1:
            setup = [scratch, started]
            dist.broadcast_object_list(setup, src=0, device=device)
            scratch, started = setup
        fit_components(checkpoint_path, out, minutes, runtime, Path(scratch), started)


def fit_components(checkpoint_path, out, minutes, runtime, scratch, started):
    device = runtime.device
    primary = runtime.rank == 0
    distributed = runtime.world > 1
    deadline = started + minutes * 60
    detector_deadline = started + minutes * 60 * .60
    if primary:
        checkpoint_sha256 = digest(checkpoint_path)
        segmenter, checkpoint = load_checkpoint(checkpoint_path, device)
        segmenter.requires_grad_(False)
        names = sorted(checkpoint["split"]["train"])
        confirmation = sorted(checkpoint["split"]["val"])
        if not names or not confirmation or set(names) & set(confirmation):
            raise ValueError("Proposal training requires nonempty, disjoint checkpoint train and validation splits")
        # Limit expensive full-frame feature generation to a seeded fitting subset.
        tune = fraction_subset(names, min(47 / len(names), 1.), checkpoint.get("seed", 42))[:47]
        prepared_path, _ = prepare_training_annotations(
            ANNOTATION_PATH, names, CACHE_DIR, checkpoint.get("annotation_policy", "none"))
        training_coco = load_coco(prepared_path)
        cohorts = {"confirmation": confirmation}
        images, targets = data_for(checkpoint, cohorts, root=scratch, min_area=200, coco=training_coco,
                                   check_budget=lambda: check_time(detector_deadline))
    if distributed:
        dist.barrier()
    if not primary:
        images = np.load(scratch / "images.npy", mmap_mode="r")
        targets = np.load(scratch / "targets.npy", mmap_mode="r")
    try:
        detector, stats = fit_detector(images, targets, 92, device, wide=True,
                                       deadline=detector_deadline, runtime=runtime)
    finally:
        images._mmap.close()
        targets._mmap.close()
    if not stats["steps"]:
        raise TimeoutError("No detector training batches fit in the budget")

    if primary:
        # Leave time for optimizer updates after generating the augmented examples.
        prep_end = perf_counter() + max(0, deadline - perf_counter()) * .75
        center_end = perf_counter() + max(0, prep_end - perf_counter()) * .35
        center_data, center_views = center_examples(detector, names, device, center_end, training_coco)
        mask_data, mask_views = mask_examples(segmenter, detector, tune, device, prep_end, training_coco)
        del segmenter, checkpoint
        print(f"Proposal scorer examples: mask={len(mask_data[0])} from {mask_views} views; "
              f"center={len(center_data[0])} from {center_views} views", flush=True)
        if distributed:
            np.savez(scratch / "scorers.npz", *mask_data, *center_data)
    if distributed:
        dist.barrier()
    if not primary:
        with np.load(scratch / "scorers.npz") as arrays:
            mask_data = tuple(arrays[key] for key in arrays.files[:3])
            center_data = tuple(arrays[key] for key in arrays.files[3:])
    torch.manual_seed(2811)
    components = new_scorers(mask_data[0].shape[1], device)
    components["detector"] = (detector,)
    for kind, data, minimum in (("mask", mask_data, .005), ("center", center_data, .003)):
        features_tensor = torch.from_numpy(data[0])
        for model in components[kind]:
            model.center.copy_(features_tensor.mean(0))
            model.scale.copy_(features_tensor.std(0, unbiased=False).clamp_min(minimum))
    # Share the remaining optimization time so each scorer gets a turn.
    jobs = [("mask", i, model) for i, model in enumerate(components["mask"])]
    jobs += [("center", i, model) for i, model in enumerate(components["center"])]
    steps = {"mask": [], "center": []}
    for job, (kind, index, model) in enumerate(jobs):
        now = perf_counter()
        if runtime.expired(deadline, 0):
            raise TimeoutError("The proposal training budget expired before every component could be fitted")
        stage_end = now + (deadline - now) / (len(jobs) - job)
        torch.manual_seed(2811 + index + runtime.rank)
        if kind == "mask":
            count = train_stage(model, mask_data, epochs=(62, 53)[index],
                                ranking=(.38, .15)[index], lr=.0018,
                                deadline=stage_end, runtime=runtime)
        else:
            _, count = fit(model, center_data, device, seed=4905 + index,
                           epochs=54, rate=.002, deadline=stage_end, runtime=runtime)
        if not count:
            raise TimeoutError(f"No training batches fit for {kind} scorer {index + 1}")
        steps[kind].append(count)
        if primary:
            print(f"{kind} scorer {index + 1}: {count} updates", flush=True)

    if not primary:
        return
    bundle = {
        "version": 2,
        "mask_columns": mask_data[0].shape[1],
        "checkpoint_sha256": checkpoint_sha256,
        "weights": {name: [model.cpu().state_dict() for model in models]
                    for name, models in components.items()},
        "fitting_files": {"detector_and_center": names, "mask": tune},
        "confirmation_files": cohorts["confirmation"],
        "stats": {"detector": stats, "scorer_steps": steps, "detector_min_area": 200,
                  "scorer_views": {"mask": mask_views, "center": center_views},
                  "scorer_examples": {"mask": len(mask_data[0]), "center": len(center_data[0])},
                  "budget_minutes": minutes, "elapsed_seconds": perf_counter() - started,
                  "compiled": runtime.compile_model, "world_size": runtime.world},
    }
    with TemporaryDirectory(prefix="proposal_save_", dir=out.parent) as scratch:
        temporary = Path(scratch) / "weights.pt"
        torch.save(bundle, temporary)
        temporary.rename(out)
    print(f"Wrote {out} in {bundle['stats']['elapsed_seconds'] / 60:.2f} minutes", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="segmenter checkpoint from your training run")
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT / "runs/proposals/weights.pt")
    parser.add_argument("--max-training-minutes", type=float, default=45.0,
                        help="shared wall-clock budget for preparation and fitting (default: 45 minutes)")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                        help="compile the detector and scorer training forwards with torch.compile")
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_training_minutes) or args.max_training_minutes <= 0:
        parser.error("--max-training-minutes must be a finite positive number")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ["RANK"]) if world > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world:
        parser.error("proposal DDP requires a single-node torchrun launch")
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        if world > torch.cuda.device_count():
            parser.error("proposal DDP needs one visible CUDA GPU per worker")
        torch.cuda.set_device(device)
    if args.compile:
        check_compile_support(device)
    if world > 1:
        # Other ranks can wait while rank zero prepares the training data.
        timeout = timedelta(minutes=max(50, args.max_training_minutes + 5))
        dist.init_process_group(ddp_backend(device), timeout=timeout)
    try:
        if rank == 0:
            print(f"Proposal training on {device}: compile={args.compile}, world_size={world}", flush=True)
        runtime = ProposalTraining(device, compile_model=args.compile, rank=rank, world=world)
        train(args.checkpoint, args.out, args.max_training_minutes, device, runtime=runtime)
    finally:
        if world > 1:
            dist.destroy_process_group()


def launch_training(argv, *, processes=1):
    """Launch the notebook's auxiliary training stage using its configured paths."""
    if processes == 1:
        return main(argv)
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc-per-node", str(processes), "-m", "pipeline.train_proposals", *argv],
                   cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
