"""Six hand-set output-head edits, sharing one frozen backbone pass per view."""
import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inference_study.study import (
    BASELINE, BINS, MODEL, OUTPUT, PROTOCOL, TRAIN_IMAGES, evaluate, ground_truth,
    load_coco, load_gray, metrics, read, save, unpack, validation_cohorts,
)
from pipeline.models import load_checkpoint
from pipeline.predict import blend_window

PRESET = Path(__file__).with_name("manual_head_preset.json")
# primary scale, nearest auxiliary scale, primary bias offset (logit units)
EDITS = {
    "bias_up": (1., 0., .35),
    "bias_down": (1., 0., -.35),
    "soft": (.8, 0., 0.),
    "sharp": (1.25, 0., 0.),
    "aux20": (.8, .2, 0.),
    "aux35": (.65, .35, .20),
}


def copy_head(head, scale, offset=0.):
    changed = deepcopy(head)
    with torch.no_grad():
        changed.weight.mul_(scale)
        changed.bias.mul_(scale).add_(offset)
    return changed


class HeadBank(nn.Module):
    def __init__(self, model, names):
        super().__init__()
        self.model = model.eval()
        self.names = tuple(names)
        self.primary = nn.ModuleDict()
        self.auxiliary = nn.ModuleDict()
        for name in self.names:
            if name == "original":
                continue
            primary, aux, bias = EDITS[name]
            self.primary[name] = copy_head(model.output, primary, bias)
            if aux:
                self.auxiliary[name] = copy_head(model.side_outputs[0], aux)

    def forward(self, batch):
        features = {}
        main = self.model.output.register_forward_pre_hook(
            lambda _module, inputs: features.update(main=inputs[0]))
        aux = self.model.decoders["1"].register_forward_hook(
            lambda _module, _inputs, output: features.update(aux=output))
        try:
            original = self.model(batch)
        finally:
            main.remove()
            aux.remove()
        logits = []
        for name in self.names:
            score = original if name == "original" else self.primary[name](features["main"])
            if name in self.auxiliary:
                side = self.auxiliary[name](features["aux"])
                score = score.float() + F.interpolate(side.float(), size=score.shape[-2:],
                                                       mode="bilinear", align_corners=False)
            logits.append(score.float())
        return torch.cat(logits, dim=1)


@torch.inference_mode()
def probability_maps(bank, image, device, coords):
    pixels = torch.tensor(image, dtype=torch.float32).div_(255.)
    weight = np.zeros(image.shape, dtype=np.float32)
    total = np.zeros((len(bank.names), *image.shape), dtype=np.float32)
    window = blend_window(256, 128)
    for i in range(0, len(coords), 4):
        chunk = coords[i:i+4]
        batch = torch.stack([pixels[y:y+256, x:x+256] for y, x in chunk]).unsqueeze(1).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(bank(batch))
            probs += torch.sigmoid(bank(batch.flip(-1))).flip(-1)
            probs += torch.sigmoid(bank(batch.flip(-2))).flip(-2)
            probs /= 3
        for (y, x), values in zip(chunk, probs.cpu().numpy()):
            total[:, y:y+256, x:x+256] += values * window
            weight[y:y+256, x:x+256] += window
    return np.divide(total, weight, out=total, where=weight > 0)


def tune():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["tune"]
    bank = HeadBank(model, ("original", *EDITS))
    truth = ground_truth(load_coco(), names)
    configs = [dict(head=head, threshold=threshold, min_area=475, small_area=small, confidence=confidence)
               for head in bank.names for threshold in (.65, .70, .75)
               for small, confidence in ((475, 1.), (350, .89), (250, .95), (150, .98))]
    requested = defaultdict(lambda: defaultdict(list))
    for i, cfg in enumerate(configs):
        requested[cfg["head"]][cfg["threshold"]].append(i)
    totals = np.zeros((len(configs), 4+len(BINS)+1))
    for i, name in enumerate(names, 1):
        folder = OUTPUT / "maps" / Path(name).stem
        coords = read(folder / "baseline.json")["coords"]
        image = load_gray(TRAIN_IMAGES / name)
        drawings = unpack(truth[name])
        maps = probability_maps(bank, image, device, coords)
        if i == 1:
            # The baseline multiplies by the weights once between adaptive hops.
            np.testing.assert_allclose(maps[0], np.load(folder / "baseline.npy"), atol=2e-6)
        for head, prob in zip(bank.names, maps):
            for threshold, indices in requested[head].items():
                totals[indices] += evaluate(prob, drawings, threshold, [configs[j] for j in indices])
        if i % 5 == 0 or i == len(names):
            print(f"manual heads tune {i}/{len(names)}", flush=True)
    rows = sorted([dict(config=cfg, **metrics(value)) for cfg, value in zip(configs, totals)],
                  key=lambda row: row["pq"], reverse=True)
    save(OUTPUT / "manual_head_tune_summary.json", rows)
    baseline = next(row for row in rows if row["config"] == dict(
        head="original", threshold=BASELINE["threshold"], min_area=BASELINE["min_area"],
        small_area=BASELINE["small_area"], confidence=BASELINE["confidence"]))
    eligible = [row for row in rows if row["config"]["head"] != "original" and row["pq"] > baseline["pq"]
                and sum(row["matches_by_size"][:3]) > sum(baseline["matches_by_size"][:3])]
    print(f"Best overall {rows[0]}", flush=True)
    if eligible:
        winner = eligible[0]
        preset = dict(config=winner["config"], tune_metrics=winner, tune_baseline=baseline,
                      edits={name: list(values) for name, values in EDITS.items()},
                      checkpoint_sha256=read(PROTOCOL)["checkpoint_sha256"])
        if PRESET.exists() and read(PRESET) != preset:
            raise FileExistsError("The manual preset has already been frozen")
        save(PRESET, preset)
        print(f"Frozen manual head candidate {winner}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    tune()
