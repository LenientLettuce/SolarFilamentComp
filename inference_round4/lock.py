"""Freeze the development choice before opening confirmation annotations."""

import argparse
from hashlib import sha256
from shutil import copyfile

from inference_round3.lock import PRESET as PREVIOUS
from inference_round4.appearance import PRETRAIN
from inference_round4.data import CACHE, DIR, acceptable
from inference_study.study import PROTOCOL, read, save


PRESET = DIR / "locked.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    report = read(CACHE/"fusion_development.json")
    prior = report["reference"]
    candidates = [r for r in report["rows"] if acceptable(r,prior)]
    if not candidates:
        raise ValueError("No compatible candidate improved both mid-size rates")
    best = candidates[0]
    print(best,flush=True)
    if args.write:
        if PRESET.exists():
            raise FileExistsError(PRESET)
        if best["overall"]["pq"] < .410:
            raise ValueError("No qualifying contour selector cleared .410 development PQ")
        artifact = DIR/"contour_appearance.pt"
        copyfile(PRETRAIN,artifact)
        protocol = read(PROTOCOL)
        save(PRESET,dict(checkpoint_sha256=protocol["checkpoint_sha256"],
                         round3_sha256=digest(PREVIOUS), appearance=dict(file=artifact.name,sha256=digest(artifact)),
                         confirmation=protocol["cohorts"]["confirmation"],
                         selection=best, reference_development=prior))


if __name__ == "__main__":
    main()
