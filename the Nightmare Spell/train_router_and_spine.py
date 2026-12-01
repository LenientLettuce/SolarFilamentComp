"""Train the widened router and resume SPINE, after the ranker continuation."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import psutil
import torch
from torch.nn import functional as F

from wide_tile_router import HERE, ORIGINAL_CHANNELS, REFERENCE, SOURCE, WIDE_CHANNELS, WideTileRouter
from MOAB.routing import COORDS, DrawingTargets, crop
from MOAB.routing_backend import sha256
from MOAB.storage import read_json, save_torch, write_json
from pipeline import data
from spine_proposal import SPINE_REGION_SETTINGS, SpineProposal, image_tensor, preprocess, spine_target

OUTPUT = HERE / "SPINE Nightmare" / "router_and_spine"
RANKER_PROGRESS = HERE / "SPINE Nightmare" / "ranker_continuation_1h" / "progress.json"
ROUTER_SPLIT = HERE / "Remove/better router/run_002/manifest.json"
SPINE_ORIGINAL = HERE / "spine_proposal_run_005"


def epoch_update(batches, objective, optimizer, scaler, device):
    total = torch.zeros((), device=device)
    updates = 0
    started = time.monotonic()
    for index, batch in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss = objective(batch)
        before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        updates += scaler.get_scale() >= before
        total += loss.detach()
    mean = float(total / index)
    seconds = time.monotonic() - started
    if not np.isfinite(mean) or not updates:
        raise RuntimeError(f"Epoch produced invalid loss or zero optimizer updates: {mean}, {updates}")
    return mean, int(updates), seconds


def average_precision(labels, probabilities):
    truth = labels.ravel()[np.argsort(-probabilities.ravel(), kind="stable")].astype(float)
    return float(((truth.cumsum() / np.arange(1, len(truth) + 1)) * truth).sum() / max(1, truth.sum()))


def sample_router(labels, hard_scores, rng):
    samples = []
    for frame, (truth, scores) in enumerate(zip(labels, hard_scores, strict=True)):
        for mask, count in ((truth, 8), (~truth & (scores >= .09), 8), (~truth, 4)):
            pool = np.flatnonzero(mask)
            samples.extend((frame, int(tile)) for tile in rng.choice(pool, min(count, len(pool)), replace=False))
    rng.shuffle(samples)
    return samples


def augment(inputs, targets, rng):
    turns = int(rng.integers(4))
    inputs, targets = inputs.rot90(turns, (-2, -1)), targets.rot90(turns, (-2, -1))
    if rng.random() < .5:
        inputs, targets = inputs.flip(-1), targets.flip(-1)
    return inputs, targets


@torch.inference_mode()
def added_channel_effect(model, pixels, original_hidden):
    scores = model(pixels)

    def mute_from(start):
        def mute(module, inputs, output):
            modified = output.clone()
            modified[:, start:] = 0
            return modified
        return mute

    hooks = [model.encoder[5*i+4].register_forward_hook(mute_from(width))
             for i, width in enumerate(ORIGINAL_CHANNELS)]
    hooks.append(model.classifier[1].register_forward_hook(mute_from(original_hidden)))
    try:
        return float((scores - model(pixels)).abs().max())
    finally:
        for hook in hooks:
            hook.remove()


def router_train(out, coco, device, smoke):
    out.mkdir(parents=True, exist_ok=True)
    split = read_json(ROUTER_SPLIT)["split"]
    if smoke:
        split = {key: names[:4] for key, names in split.items()}
    if len(set().union(*split.values())) != sum(map(len, split.values())):
        raise ValueError("Router cohorts overlap.")
    seed = read_json(ROUTER_SPLIT)["seed"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    initial = SOURCE / "router.pth"
    original = REFERENCE.NativeRouter().to(device).eval().requires_grad_(False)
    original.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True)["model"])
    model = WideTileRouter().to(device)
    model.initialize_from(original)
    original_params = sum(p.numel() for p in original.parameters())
    params = sum(p.numel() for p in model.parameters())
    if params != 2 * original_params:
        raise ValueError(f"Expected exactly double the parameters, got {params}/{original_params}.")
    print(f"Router: {original_params} -> {params} parameters; preparing native data.", flush=True)
    targets = DrawingTargets(coco)
    images, spatial, labels, original_scores = {}, {}, {}, {}
    for group, files in split.items():
        images[group] = np.empty((len(files), data.IMAGE_SIZE, data.IMAGE_SIZE), np.uint8)
        spatial[group] = np.empty((len(files), 128, 128), np.uint8)
        labels[group] = np.empty((len(files), len(COORDS)), bool)
        original_scores[group] = np.empty(labels[group].shape, np.float32)
        for i, name in enumerate(files):
            raw = data.load_gray(data.TRAIN_IMAGES / name)
            union = np.logical_or.reduce(targets.masks(name))
            images[group][i] = raw
            spatial[group][i] = union.reshape(128, 16, 128, 16).max((1, 3))
            labels[group][i] = [crop(union, coord).any() for coord in COORDS]
            original_scores[group][i] = REFERENCE.scores(original, raw, COORDS, device)
            if i == 0 or (i+1) % 50 == 0 or i+1 == len(files):
                print(f"Router preparation {group}: {i+1}/{len(files)}", flush=True)

    def score_group(network, group):
        return np.stack([REFERENCE.scores(network, raw, COORDS, device) for raw in images[group]])

    def objective(batch):
        pixels = np.stack([crop(images["train"][f], COORDS[t]) for f, t in batch])
        local_targets = np.stack([crop(spatial["train"][f], tuple(v//16 for v in COORDS[t]), 16)
                                  for f, t in batch])
        pixels = torch.from_numpy(pixels).to(device, dtype=torch.float32).unsqueeze(1).div_(255)
        local_targets = torch.from_numpy(local_targets).to(device, dtype=torch.float32).unsqueeze(1)
        pixels, local_targets = augment(pixels, local_targets, rng)
        truth = torch.tensor([labels["train"][f, t] for f, t in batch], device=device, dtype=torch.float32)
        logits, local = model(pixels, return_spatial=True)
        return (F.binary_cross_entropy_with_logits(logits, truth)
                + .2 * F.binary_cross_entropy_with_logits(local, local_targets, pos_weight=positive_weight))

    x = torch.from_numpy(np.stack([crop(images["train"][0], coord) for coord in COORDS[:8]]))
    x = x.to(device, dtype=torch.float32).unsqueeze(1).div_(255)
    with torch.no_grad(), torch.backends.cudnn.flags(allow_tf32=False):
        for widened, prior in zip(model(x, True), original(x, True), strict=True):
            torch.testing.assert_close(widened, prior, atol=1e-5, rtol=1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    positive_weight = torch.tensor(5., device=device)
    best_ap = -1.
    elapsed = 0.
    history = []
    while elapsed < 3600:
        samples = sample_router(labels["train"], original_scores["train"], rng)
        model.train()
        loss, updates, seconds = epoch_update(
            (samples[i:i+32] for i in range(0, len(samples), 32)), objective, optimizer, scaler, device)
        elapsed += seconds
        model.eval()
        if not history:
            effect = added_channel_effect(model, x, original.classifier[0].out_features)
            if effect <= 1e-7:
                raise RuntimeError("New router channels have no measurable effect after training.")
            print(f"Router added-channel ablation changes logits by up to {effect:.6f}.", flush=True)
        ap = average_precision(labels["tuning"], score_group(model, "tuning"))
        history.append(dict(epoch=len(history)+1, loss=loss, tuning_tile_ap=ap, updates=updates,
                            training_seconds=elapsed))
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                          scaler=scaler.state_dict(), original_sha256=sha256(initial),
                          widths=WIDE_CHANNELS, original_widths=ORIGINAL_CHANNELS, parameters=params,
                          **history[-1])
        save_torch(out / "latest.pth", checkpoint)
        if ap > best_ap:
            best_ap = ap
            save_torch(out / "router.pth", checkpoint)
        write_json(out / "training_history.json", history)
        print(f"Router {history[-1]}", flush=True)
        if smoke:
            break
    best = torch.load(out / "router.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    calibration = score_group(model, "calibration")
    positives = calibration[labels["calibration"]]
    cutoff = float(np.quantile(positives, .05, method="lower"))
    final = score_group(model, "validation")
    legacy = original_scores["validation"]
    truth = labels["validation"]
    def summarize(values, threshold):
        selected = values >= threshold
        return dict(tile_ap=average_precision(truth, values), tile_recall=float(selected[truth].mean()),
                    mean_tiles=float(selected.sum(axis=1).mean()), cutoff=threshold)
    best["threshold"] = cutoff
    save_torch(out / "router.pth", best)
    write_json(out / "metrics.json", dict(parameters=params, original_parameters=original_params,
               training_seconds=elapsed, epochs=len(history), best_epoch=best["epoch"],
               validation_frames=len(truth), added_channel_logit_effect_after_first_epoch=effect,
               architecture=dict(channels=WIDE_CHANNELS, original=ORIGINAL_CHANNELS),
               original=summarize(legacy, read_json(SOURCE / "routing.json")["threshold"]),
               widened=summarize(final, cutoff)))


def spine_data(coco, filenames):
    annotations = data.annotations_by_drawing(coco)
    drawings = data.drawings_by_file(coco)
    inputs = np.empty((len(filenames), 2, 1024, 1024), np.uint8)
    targets = np.empty((len(filenames), 1, 1024, 1024), np.uint8)
    for i, name in enumerate(filenames):
        inputs[i] = preprocess(data.load_gray(data.TRAIN_IMAGES / name))
        targets[i, 0] = spine_target([a["spine"] for drawing in drawings[name]
                                      for a in annotations.get(drawing, ()) if a.get("spine")])
        if i == 0 or (i+1) % 100 == 0 or i+1 == len(filenames):
            print(f"SPINE preparation: {i+1}/{len(filenames)}", flush=True)
    return inputs, targets


def soft_dice(logit, target):
    probability = logit.float().sigmoid()
    dims = (1, 2, 3)
    return (2 * (probability * target).sum(dims) + 1) / (probability.sum(dims) + target.sum(dims) + 1)


def spine_train(out, coco, device, smoke):
    out.mkdir(parents=True, exist_ok=True)
    last = torch.load(SPINE_ORIGINAL / "latest.pth", map_location="cpu", weights_only=True)
    published = torch.load(SPINE_ORIGINAL / "spine_proposal.pth", map_location="cpu", weights_only=True)
    train, val = last["files"], published["validation_files"]
    if set(train) != set(published["train_files"]) or set(train) & set(val):
        raise ValueError("SPINE checkpoint and datasets disagree.")
    if smoke:
        train, val = train[:4], val[:4]
    x, y = spine_data(coco, train)
    vx, vy = spine_data(coco, val)
    model = SpineProposal(last["width"]).to(device, memory_format=torch.channels_last)
    model.load_state_dict(last["model"])
    optimizer = torch.optim.AdamW(model.parameters(), fused=device.type == "cuda")
    optimizer.load_state_dict(last["optimizer"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    if device.type == "cuda":
        scaler.load_state_dict(last["scaler"])
    batch_size = last["batch_size"]
    rng = np.random.default_rng(42 + last["epochs"])
    weight = torch.tensor(8., device=device)

    @torch.inference_mode()
    def validation():
        model.eval()
        dices = []
        for i in range(0, len(vx), batch_size):
            inputs = image_tensor(vx[i:i+batch_size], device)
            targets = torch.from_numpy(vy[i:i+batch_size]).to(device, dtype=torch.float32)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                dices.extend(soft_dice(model(inputs), targets).cpu().tolist())
        return float(np.mean(dices))

    def objective(indexes):
        inputs = image_tensor(x[indexes], device)
        targets = torch.from_numpy(y[indexes]).to(device, dtype=torch.float32)
        inputs, targets = augment(inputs, targets, rng)
        logits = model(inputs)
        return .5 * F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight) + .5 * (
            1 - soft_dice(logits, targets).mean())

    original_dice = validation()
    best_dice = original_dice
    best_epoch = last["epochs"]
    published["spine_region_settings"] = SPINE_REGION_SETTINGS
    save_torch(out / "spine_proposal.pth", published)
    print(f"SPINE: restored epoch {best_epoch}, AdamW and AMP state; validation soft Dice {best_dice:.6f}.",
          flush=True)
    elapsed = 0.
    history = []
    while elapsed < 3600:
        indices = rng.permutation(len(x))
        model.train()
        loss, updates, seconds = epoch_update(
            (indices[i:i+batch_size] for i in range(0, len(indices), batch_size)), objective,
            optimizer, scaler, device)
        elapsed += seconds
        dice = validation()
        row = dict(epoch=last["epochs"]+len(history)+1, loss=loss, updates=updates,
                   validation_soft_dice=dice, training_seconds=elapsed)
        history.append(row)
        all_history = last["history"] + history
        save_torch(out / "latest.pth", dict(files=last["files"], epochs=row["epoch"], width=last["width"],
                   batch_size=batch_size, model=model.state_dict(), optimizer=optimizer.state_dict(),
                   scaler=scaler.state_dict(), history=all_history, lr_schedule="constant_at_previous_floor"))
        if dice > best_dice:
            best_dice, best_epoch = dice, row["epoch"]
            save_torch(out / "spine_proposal.pth",
                       {**published, "model": model.state_dict(), "history": all_history})
        write_json(out / "training_history.json", history)
        print(f"SPINE {row}", flush=True)
        if smoke:
            break
    write_json(out / "metrics.json", dict(training_seconds=elapsed, full_epochs=len(history),
               source_epoch=last["epochs"], best_epoch=best_epoch, last_epoch=history[-1]["epoch"],
               validation_frames=len(val), original_soft_dice=original_dice, best_soft_dice=best_dice,
               last_soft_dice=history[-1]["validation_soft_dice"], batch_size=batch_size,
               optimizer_restored=True, training_loss="0.5 BCE with positive weight 8 + 0.5 soft Dice loss"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranker-pid", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = OUTPUT if not args.smoke else OUTPUT.with_name(OUTPUT.name + "_smoke")
    if not args.smoke:
        print(f"Waiting for ranker completion (PID {args.ranker_pid}).", flush=True)
        while not RANKER_PROGRESS.exists() or read_json(RANKER_PROGRESS)["stage"] != "complete":
            if not args.ranker_pid or not psutil.pid_exists(args.ranker_pid):
                raise RuntimeError("The ranker exited before reporting successful completion.")
            time.sleep(15)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Local CUDA is required for the scheduled router and SPINE training.")
    device = torch.device("cuda")
    coco = data.load_coco()
    for name, train in (("router", router_train), ("spine", spine_train)):
        if not (out / name / "metrics.json").exists():
            write_json(out / "progress.json", dict(stage=name))
            train(out / name, coco, device, args.smoke)
    write_json(out / "progress.json", dict(stage="complete", router=read_json(out / "router/metrics.json"),
                                         spine=read_json(out / "spine/metrics.json")))
    print("Router and SPINE training complete.", flush=True)


if __name__ == "__main__":
    main()
