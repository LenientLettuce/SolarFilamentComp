"""Run the same MOAB workflow from the notebook or a supervised Python process."""

import argparse
import os
from pathlib import Path

from MOAB.memory import limit_working_set
from MOAB.monitor import emit
from MOAB.storage import read_json, write_json


def run(run_dir, *, seed=42, batch_size=6, smoke=False):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    limit = limit_working_set()
    print(f"Windows hard working-set maximum: {limit:,} bytes", flush=True)
    # Set these before OpenMP or CUDA loads. All data loading stays in this process.
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    import torch
    from pipeline import data
    from MOAB import segmenters

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("MOAB requires the local CUDA GPU for the timed training run.")
    device = torch.device("cuda")
    settings = dict(seed=seed, smoke=smoke, batch_size=batch_size,
                    base_min_seconds=3 * 3600, base_max_seconds=5 * 3600, expert_seconds=90 * 60)
    coco = data.load_coco()
    cohorts = segmenters.experiment_split(coco, data.SPLIT_PATH, seed, smoke)
    manifest = dict(settings=settings, cohorts=cohorts, data_root=str(data.DATASET_ROOT),
                    working_set_limit_bytes=limit)
    manifest_path = run_dir / "run.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("The run settings or dataset split changed. Use a new run directory.")
    write_json(manifest_path, manifest)
    emit(run_dir, "setup", "completed",
         f"{torch.cuda.get_device_name()}. Files: " + ", ".join(
             f"{name}={len(files)}" for name, files in cohorts.items()))
    results = {}
    for stage in ("base", "small", "large"):
        results[stage] = segmenters.fit(coco, run_dir, stage, cohorts, device, settings, emit)
        torch.cuda.empty_cache()

    from MOAB.ensemble import run_ensemble

    results["ensemble"] = run_ensemble(coco, run_dir, cohorts, device, settings, emit)
    write_json(run_dir / "result.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="Use tiny split subsets and two model batches.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run(args.run_dir, seed=args.seed, batch_size=args.batch_size, smoke=args.smoke)


if __name__ == "__main__":
    main()
