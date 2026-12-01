"""Fit and validate the MOAB per-filament primary and supplement selector."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from MOAB.memory import limit_working_set


def collect(run_dir, manifest, postprocess):
    import torch

    from MOAB.filament_candidates import Candidate, build_candidates, predict_members
    from MOAB.routing import TileRouter
    from MOAB.segmenters import load_models
    from pipeline import data

    signature = hashlib.sha256()
    for path in (run_dir / "run.json", run_dir / "postprocess.json", run_dir / "router.pth",
                 *(run_dir / name / "best_model.pth" for name in ("base", "small", "large")),
                 Path(__file__).with_name("filament_candidates.py")):
        with path.open("rb") as handle:
            signature.update(hashlib.file_digest(handle, "sha256").digest())
    cache = run_dir / "cache" / "filament_candidates" / signature.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    filenames = [name for cohort in ("gate", "calibration", "val") for name in manifest["cohorts"][cohort]]
    device = torch.device("cuda")
    checkpoint = torch.load(run_dir / "router.pth", map_location=device, weights_only=True)
    router = TileRouter().to(device).eval()
    router.load_state_dict(checkpoint["model"])
    models = load_models(run_dir, device)
    for model in models:
        model.to(memory_format=torch.channels_last)
    batch = manifest["settings"]["batch_size"]
    records = {}
    built = 0
    for index, name in enumerate(filenames, 1):
        image_path = data.TRAIN_IMAGES / name
        stat = image_path.stat()
        key = hashlib.sha256(f"{image_path}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()).hexdigest()[:24]
        path = cache / f"{key}.json.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                content = json.load(handle)
            records[name] = [decode_candidate(row, Candidate) for row in content]
        else:
            image = data.load_gray(image_path)
            maps = predict_members(image, router, checkpoint["threshold"], models, device, batch)
            rows = build_candidates(maps, image, postprocess)
            records[name] = rows
            temporary = path.with_suffix(".tmp")
            with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as handle:
                json.dump([encode_candidate(row) for row in rows], handle, allow_nan=False)
            temporary.replace(path)
            built += 1
        if index % 10 == 0 or index == len(filenames):
            print(f"Prepared candidates for {index}/{len(filenames)} frames ({built} newly inferred)", flush=True)
    return records


def encode_candidate(candidate):
    return [candidate.mask["size"], candidate.mask["counts"].decode("ascii"), candidate.features.tolist(),
            candidate.anchor, candidate.primary, candidate.supplement, candidate.mode]


def decode_candidate(record, candidate_type):
    import numpy as np

    shape, counts, features, anchor, primary, supplement, mode = record
    return candidate_type(dict(size=shape, counts=counts.encode("ascii")), np.asarray(features, dtype=np.float32),
                          anchor, primary, supplement, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    limit_working_set()
    import torch

    from MOAB.storage import read_json

    torch.set_num_threads(2)
    manifest = read_json(run_dir / "run.json")
    postprocess = read_json(run_dir / "postprocess.json")["winner"]
    print("Preparing primary and supplemental mask candidates with TTA and Hann blending.", flush=True)
    candidates = collect(run_dir, manifest, postprocess)
    torch.cuda.empty_cache()

    from MOAB.filament_ranker import fit_and_evaluate

    fit_and_evaluate(run_dir, manifest["cohorts"], candidates, postprocess, manifest["settings"]["seed"])


if __name__ == "__main__":
    main()
