"""Train a local image-and-mask quality scorer. It emits scores only."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inference_round2.tune import split_folds
from inference_round4.data import CACHE, development
from inference_study.study import read


PRETRAIN = CACHE / "patch_pretrain_v1.pt"
SCORES = CACHE / "patch_oof_v1.npz"


class PatchVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(32*6+3, 48), nn.SiLU(), nn.Dropout(.17), nn.Linear(48, 3))

    def forward(self, x, shape):
        encoded = self.encoder(x-.5)
        weights = F.avg_pool2d(x[:, 2:3], 4)
        inside = (encoded*weights).sum((-1,-2)) / weights.sum((-1,-2)).clamp_min(1e-4)
        outside = (encoded*(1-weights)).sum((-1,-2)) / (1-weights).sum((-1,-2)).clamp_min(1e-4)
        shape = shape - shape.new_tensor([4.3, 4.3, 7.2])
        pooled = F.adaptive_avg_pool2d(encoded, (2, 2)).flatten(1)
        return self.head(torch.cat((pooled, inside, inside-outside, shape), dim=1)).sigmoid()


def paths_for(names, kind):
    folder = CACHE / f"patch_{kind}"
    return [folder / (Path(name).stem+".npz") for name in names]


def arrays(paths, device):
    chunks = []
    for path in paths:
        if not path.exists():
            continue
        with np.load(path) as data:
            chunks.append([data[key] for key in ("patches", "geometry", "target")])
    if not chunks:
        raise ValueError("No patch examples are available")
    return tuple(torch.from_numpy(np.concatenate(items)).to(device) for items in zip(*chunks))


def augment(patch, shape, rng):
    patch = patch.float()/255
    if rng.random() < .5:
        patch = patch.flip(-1)
    if rng.random() < .5:
        patch = patch.flip(-2)
    if rng.random() < .5:
        patch = patch.transpose(-1, -2)
        shape = shape[:, [1, 0, 2]]
    # Vary exposure without changing the annotation or candidate geometry.
    patch[:, :1] = (patch[:, :1]*float(rng.uniform(.90, 1.10)) + float(rng.uniform(-.035,.035))).clamp(0,1)
    return patch, shape


def train(model, data, epochs, rate, seed):
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.035, fused=device.type=="cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=rate*.12)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    patch, shape, target = data
    weights = target.new_tensor([1., .55, .55])
    model.train()
    for epoch in range(epochs):
        total = 0.
        for indexes in torch.randperm(len(target), device=device).split(160):
            x, dims = augment(patch[indexes], shape[indexes], rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                y = model(x, dims)
            loss = ((y.float()-target[indexes]).square()*weights).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        scheduler.step()
        if epoch in (0, epochs-1) or (epoch+1) % 8 == 0:
            print(f"appearance epoch {epoch+1}/{epochs} summed loss {total.item():.4f}", flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, patches, geometry):
    device = next(model.parameters()).device
    patches = torch.from_numpy(patches).to(device=device)
    geometry = torch.from_numpy(geometry).to(device=device)
    results = []
    for x, g in zip(patches.split(160), geometry.split(160), strict=True):
        x = x.float()/255
        variants = (model(x,g), model(x.flip(-1),g), model(x.flip(-2),g))
        results.append(torch.stack(variants).mean(0).cpu().numpy())
    return np.concatenate(results)


def pretrained(device):
    model = PatchVerifier().to(device)
    if PRETRAIN.exists():
        model.load_state_dict(torch.load(PRETRAIN, map_location=device, weights_only=True))
        return model.eval()
    manifest = read(CACHE / "patch_source" / "manifest.json")
    source = arrays(paths_for(manifest["names"], "source"), device)
    print(f"appearance pretraining examples {len(source[0])}", flush=True)
    train(model, source, 30, .0018, 4101)
    torch.save(model.state_dict(), PRETRAIN)
    return model


def crossfit(frames, device):
    if SCORES.exists():
        with np.load(SCORES) as cached:
            return [cached[f"q{i}"] for i in range(len(frames))]
    base = pretrained(device)
    names = [f.name for f in frames]
    paths = paths_for(names, "tune")
    for frame, path in zip(frames, paths, strict=True):
        if not path.exists() and ((frame.areas >= 500) & (frame.areas <= 3000)).any():
            raise ValueError(f"Missing development patches for {frame.name}")
    output = [None] * len(frames)
    for idx, days in enumerate(split_folds(frames)):
        training = [path for name,path in zip(names,paths,strict=True) if name[:8] not in days]
        model = train(deepcopy(base), arrays(training, device), 16, .0011, 4177+idx)
        for i, f in enumerate(frames):
            if f.name[:8] not in days:
                continue
            result = np.zeros((len(f.areas), 3), np.float32)
            if paths[i].exists():
                with np.load(paths[i]) as data:
                    result[data["indexes"]] = predict(model, data["patches"], data["geometry"])
            output[i] = result
        print(f"appearance fold {idx+1}/5", flush=True)
    np.savez_compressed(SCORES, **{f"q{i}": q for i,q in enumerate(output)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.pretrain:
        pretrained(device)
    else:
        frames, *_ = development()
        crossfit(frames, device)


if __name__ == "__main__":
    main()
