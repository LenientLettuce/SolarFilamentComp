"""Lock the strongest development configuration before confirmation."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import torch

from inference_round2.predict import PRESET as REFERENCE_PRESET
from inference_round3.advanced import augment, fit_models
from inference_round3.audit import CACHE
from inference_round3.detector import MODEL_FILE, WIDE_FILE
from inference_round3.detector_study import cohort_frames, mode_for
from inference_round3.evaluation import development
from inference_round3.source import source_frames
from inference_round3.tune import qualify
from inference_round3.verifier import examples
from inference_study.study import PROTOCOL, read, save


DIR = Path(__file__).resolve().parent
PRESET = DIR / "locked.json"


def candidates():
    sources = [("transfer", None, 0., CACHE / "advanced_transfer.json")]
    for variant in ("short", "wide", "ensemble"):
        mode = mode_for(variant)
        for blend in (0., .45, 1.):
            suffix = "_mix" if blend else ""
            if blend < 1:
                sources.append(("detector", variant, blend, CACHE / f"advanced_{mode}{suffix}.json"))
            sources.append(("guided", variant, blend, CACHE / f"guided_{variant}_{blend:.2f}.json"))
            if blend == .45:
                sources.append(("guided", variant, blend, CACHE / f"guided_{variant}_{blend:.2f}_guard.json"))
    reference = read(CACHE / "audit.json")["round2"]
    options = []
    for mode, variant, blend, path in sources:
        if not path.exists():
            continue
        row = next((r for r in read(path) if qualify(r, reference)
                    and r["500_3000"]["recall"] > reference["500_3000"]["recall"]
                    and r["500_3000"]["precision"] > reference["500_3000"]["precision"]), None)
        if row:
            options.append(dict(mode=mode, variant=variant, blend=blend, result=row, source=path.name))
    return sorted(options, key=lambda option: option["result"]["overall"]["pq"], reverse=True), reference


def save_models(models, tag):
    artifacts = []
    for index, model in enumerate(models):
        path = DIR / f"{tag}_{index}.pt"
        torch.save(model.state_dict(), path)
        artifacts.append(dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                              feature_count=int(model.center.numel())))
    return artifacts


def freeze(selected, reference):
    if PRESET.exists():
        raise FileExistsError(PRESET)
    mode, variant, blend = (selected[key] for key in ("mode", "variant", "blend"))
    artifacts = {}
    if mode == "transfer" or blend:
        context = augment(development())
        source = source_frames()
        if len(source) != 80:
            raise ValueError("The transfer verifier requires 80 fitting frames")
        pretrain = examples(augment(source), max_source=5)
        artifacts["context"] = save_models(fit_models(context, 5, "transfer", pretrain), "context_verifier")
    if mode != "transfer":
        frames = augment(cohort_frames(variant=variant))
        artifacts["detector_verifiers"] = save_models(fit_models(frames, 5, mode_for(variant)), "detector_verifier")
        paths = (MODEL_FILE,) if variant == "short" else (WIDE_FILE,) if variant == "wide" else (MODEL_FILE, WIDE_FILE)
        artifacts["detectors"] = []
        for path in paths:
            dest = DIR / path.name
            copyfile(path, dest)
            artifacts["detectors"].append(dict(file=dest.name, sha256=sha256(dest.read_bytes()).hexdigest(),
                                               wide=path == WIDE_FILE))
    protocol = read(PROTOCOL)
    save(PRESET, dict(selection=selected, round2_development=reference, artifacts=artifacts,
                      checkpoint_sha256=protocol["checkpoint_sha256"],
                      reference_preset_sha256=sha256(REFERENCE_PRESET.read_bytes()).hexdigest(),
                      confirmation=protocol["cohorts"]["confirmation"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    options, reference = candidates()
    for item in options:
        print(item["mode"], item["variant"], item["blend"], item["source"],
              {k: round(item["result"][k]["pq"], 5) for k in ("overall", "500_3000", "under_500", "over_3000")},
              item["result"]["500_3000"]["tp"], item["result"]["500_3000"]["fp"], flush=True)
    if args.write:
        if not options or options[0]["result"]["overall"]["pq"] < .400:
            raise ValueError("No development setting cleared 0.400 and the size-band criteria")
        freeze(options[0], reference)


if __name__ == "__main__":
    main()
