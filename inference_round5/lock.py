"""Freeze the best eligible combined rule using only development data."""

import argparse
from hashlib import sha256
from shutil import copyfile

import torch

from inference_round4.data import acceptable, development
from inference_round4.lock import PRESET as ROUND4
from inference_round5.agreement import MODEL_PATH
from inference_round5.combine import center_inputs
from inference_round5.frame_prior import fit
from inference_round5.geometry import CACHE, DIR
from inference_round5.relative import PAIR_MODEL
from inference_study.study import PROTOCOL, read, save


PRESET = DIR/"locked.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    report = read(CACHE/"combined_development.json")
    winner = next((row for row in report["rows"] if acceptable(row,report["reference"])),None)
    if winner is None:
        raise ValueError("No round-five setting improved both mid-size rates")
    print(winner,flush=True)
    if not args.write:
        return
    if PRESET.exists():
        raise FileExistsError(PRESET)
    if winner["overall"]["pq"] < report["reference"]["overall"]["pq"]+.0015:
        raise ValueError("Development gain is too small to open confirmation")
    artifacts = {}
    for key,path,needed in (("center",MODEL_PATH,winner["center"]),("shape",PAIR_MODEL,winner["shape"])):
        if needed:
            dest = DIR/path.name
            copyfile(path,dest)
            artifacts[key] = dict(file=dest.name,sha256=digest(dest))
    calibration = None
    if winner["center"] == "frame":
        frames,*_ = development()
        _,x,y,w = center_inputs(frames,torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        mean,scale,_,coefficients = fit(x,y,w,winner["center_config"]["reg"])
        calibration = dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=coefficients.tolist())
    protocol = read(PROTOCOL)
    save(PRESET,dict(checkpoint_sha256=protocol["checkpoint_sha256"],round4_sha256=digest(ROUND4),
                     artifacts=artifacts,calibration=calibration,
                     confirmation=protocol["cohorts"]["confirmation"],
                     selection=winner,reference_development=report["reference"]))


if __name__ == "__main__":
    main()
