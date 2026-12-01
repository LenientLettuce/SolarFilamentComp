"""Learn to rank the original and edited masks by expected contribution to PQ."""

from collections import Counter
from itertools import product

import numpy as np
from pycocotools import mask as rle
import torch
from torch import nn
from torch.nn import functional as F

from MOAB.ensemble import evaluate_pixels, truth_for
from MOAB.evaluate_size_fusion import add_small_proposals, fuse, small_pq
from MOAB.filament_candidates import MIN_CANDIDATE_AREA, MEMBERS, intersections, match_targets
from MOAB.routing import DrawingTargets
from MOAB.storage import read_json, save_torch, write_json
from pipeline.data import load_coco
from pipeline.evaluate import IOU_THRESHOLD, METRIC, overlap_ious, rle_areas, score


class FilamentRanker(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.layers = nn.Sequential(nn.Linear(len(center), 40), nn.SiLU(), nn.Dropout(.12),
                                    nn.Linear(40, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, features):
        return self.layers((features - self.center) / self.scale)

    @torch.inference_mode()
    def utility(self, candidates):
        if not candidates:
            return np.empty(0, dtype=np.float32)
        features = torch.from_numpy(np.stack([candidate.features for candidate in candidates]))
        probabilities = self(features).sigmoid().numpy()
        return probabilities[:, 0] * (.5 + .5 * probabilities[:, 1])


def fit_ranker(records, truth, seed):
    features = np.stack([candidate.features for values in records.values() for candidate in values])
    labels = np.concatenate([match_targets(values, truth[name]) for name, values in records.items()])
    x, y = torch.from_numpy(features), torch.from_numpy(labels)
    torch.manual_seed(seed)
    model = FilamentRanker(x.mean(0), x.std(0, unbiased=False).clamp_min(.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.015)
    for epoch in range(36):
        for indexes in torch.randperm(len(x)).split(128):
            batch, targets = x[indexes], y[indexes]
            logits = model(batch)
            match = F.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
            quality = (.5 + .5 * logits[:, 1].sigmoid() - targets[:, 1]).square()
            loss = match + (quality * targets[:, 0]).sum() / targets[:, 0].sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in (11, 23, 35):
            print(f"Ranker epoch {epoch + 1}/36, loss {loss.item():.5f}", flush=True)
    return model.eval()


class RankedFrame:
    def __init__(self, candidates, utility):
        self.candidates = candidates
        self.utility = utility
        self.masks = [candidate.mask for candidate in candidates]
        areas = rle_areas(self.masks) if self.masks else np.empty(0)
        overlap = intersections(self.masks, self.masks, areas, areas)
        self.overlap = overlap > 0
        self.duplicates = overlap >= .6 * np.minimum(areas[:, None], areas[None, :])
        self.original = {candidate.anchor: index for index, candidate in enumerate(candidates)
                         if candidate.supplement == -1}

    def select(self, cutoff, edit_margin):
        best = self.original.copy()
        if edit_margin is not None:
            for index, candidate in enumerate(self.candidates):
                if candidate.supplement == -1:
                    continue
                anchor = candidate.anchor
                if (self.utility[index] - self.utility[self.original[anchor]] >= edit_margin
                        and self.utility[index] > self.utility[best[anchor]]):
                    best[anchor] = index
        chosen = []
        for index in sorted(best.values(), key=self.utility.__getitem__, reverse=True):
            if self.utility[index] < cutoff:
                break
            if chosen and self.duplicates[index, chosen].any():
                continue
            chosen.append(index)
        masks = [self.masks[index] for index in chosen]
        if chosen and np.triu(self.overlap[np.ix_(chosen, chosen)], k=1).any():
            kept = deconflict_with_indices(masks, chosen)
            return [(mask, self.candidates[index]) for mask, index in kept]
        return [(mask, self.candidates[index]) for mask, index in zip(masks, chosen, strict=True)
                if int(rle.area(mask)) >= MIN_CANDIDATE_AREA]


def deconflict_with_indices(masks, indexes):
    """Resolve shared pixels in rank order while keeping candidate provenance."""
    claimed = np.zeros(masks[0]["size"], dtype=bool, order="F")
    kept = []
    for mask, index in zip(masks, indexes, strict=True):
        binary = rle.decode(mask).astype(bool)
        binary &= ~claimed
        if np.count_nonzero(binary) >= MIN_CANDIDATE_AREA:
            claimed |= binary
            kept.append((rle.encode(np.asfortranarray(binary, dtype=np.uint8)), index))
    return kept


def ranked_predictions(frames, cutoff, edit_margin):
    selections = {name: frame.select(cutoff, edit_margin) for name, frame in frames.items()}
    return {name: [mask for mask, _ in selected] for name, selected in selections.items()}, selections


def calibrate(frames, truth, *, edits):
    margins = (0., .025, .05) if edits else (None,)
    sweep = []
    for cutoff, margin in product((.10, .15, .20, .25, .30, .35), margins):
        predictions, _ = ranked_predictions(frames, cutoff, margin)
        sweep.append(dict(cutoff=cutoff, edit_margin=margin, pq=score(predictions, truth)["pq"]))
    winner = max(sweep, key=lambda row: row["pq"])
    return winner, sweep


def controls(records, postprocess):
    """Reconstruct incumbent predictions from the same member features and masks."""
    outputs = {name: {} for name in (*MEMBERS, "size_rule", "small_controls_band")}
    for name, candidates in records.items():
        members = {member: [] for member in MEMBERS}
        for candidate in candidates:
            if candidate.supplement == -1 and int(rle.area(candidate.mask)) >= postprocess["min_area"]:
                members[MEMBERS[candidate.primary]].append(candidate.mask)
        for member, predictions in members.items():
            outputs[member][name] = predictions
        incumbent = fuse(members, "base", "large")
        outputs["size_rule"][name] = incumbent
        outputs["small_controls_band"][name] = add_small_proposals(
            incumbent, members["small"], keep_unmatched=False, min_area=postprocess["min_area"])
    return outputs


def chosen_roles(selections, truth):
    """Count selected sources and their qualifying matches by annotated filament area."""
    selected = Counter()
    matched = {band: Counter() for band in ("1-99", "100-474", "475-2000", "2001-2499", "2500+")}
    for name, rows in selections.items():
        if not rows:
            continue
        masks, candidates = zip(*rows)
        masks = list(masks)
        areas = rle_areas(masks)
        roles = []
        for candidate in candidates:
            primary = MEMBERS[candidate.primary]
            supplement = MEMBERS[candidate.supplement] if candidate.supplement != -1 else "none"
            key = f"{primary}/{supplement}/{candidate.mode}"
            selected[key] += 1
            roles.append(key)
        for drawing in truth[name]:
            if not drawing:
                continue
            gt_areas = rle_areas(drawing)
            overlaps = intersections(masks, drawing, areas, gt_areas)
            ious = overlap_ious(overlaps, areas, gt_areas)
            rows, columns = np.nonzero(ious > IOU_THRESHOLD)
            band_indexes = np.searchsorted((100, 475, 2001, 2500), gt_areas, side="right")
            bands = tuple(matched)
            for row, col in zip(rows, columns, strict=True):
                matched[bands[band_indexes[col]]][roles[row]] += 1
    return dict(selected=dict(selected), matched_by_area={band: dict(counts) for band, counts in matched.items()})


def fit_and_evaluate(run_dir, cohorts, candidates, postprocess, seed):
    ground_truth = truth_for(DrawingTargets(load_coco()), candidates)
    training = {name: candidates[name] for name in cohorts["gate"]}
    print(f"Training on {sum(map(len, training.values()))} hypotheses from {len(training)} held-out frames.", flush=True)
    model = fit_ranker(training, ground_truth, seed)

    calibration = {name: RankedFrame(candidates[name], model.utility(candidates[name]))
                   for name in cohorts["calibration"]}
    cal_truth = {name: ground_truth[name] for name in calibration}
    configs = {}
    sweeps = {}
    for name, edits in (("primary_only", False), ("learned_primary_and_supplement", True)):
        configs[name], sweeps[name] = calibrate(calibration, cal_truth, edits=edits)
        print(f"Calibration {name}: {configs[name]}", flush=True)
    primary_cutoff = configs["primary_only"]["cutoff"]
    edit_cutoff = configs["learned_primary_and_supplement"]["cutoff"]
    configs["supplements_at_primary_cutoff"] = max(
        (row for row in sweeps["learned_primary_and_supplement"] if row["cutoff"] == primary_cutoff),
        key=lambda row: row["pq"])
    configs["primary_only_at_supplement_cutoff"] = next(
        row for row in sweeps["primary_only"] if row["cutoff"] == edit_cutoff)
    save_torch(run_dir / "filament_selector.pth", dict(model=model.state_dict(), configs=configs,
               training_files=cohorts["gate"], calibration_files=cohorts["calibration"]))
    del calibration

    dev = {name: candidates[name] for name in cohorts["val"]}
    validation = {name: RankedFrame(values, model.utility(values)) for name, values in dev.items()}
    val_truth = {name: ground_truth[name] for name in dev}
    predictions = controls(dev, postprocess)
    roles = {}
    for name, config in configs.items():
        predictions[name], selections = ranked_predictions(validation, config["cutoff"], config["edit_margin"])
        roles[name] = chosen_roles(selections, val_truth)
    results = {name: dict(instances=score(masks, val_truth), pixels=evaluate_pixels(masks, val_truth),
                           small_filaments=small_pq(masks, val_truth))
               for name, masks in predictions.items()}
    reference = run_dir / "small_proposals_tta_hann_validation.json"
    if reference.is_file():
        saved = read_json(reference)["validation"]
        for name in ("base", "small", "large", "small_controls_band"):
            if abs(results[name]["instances"]["pq"] - saved[name]["instances"]["pq"]) > 1e-5:
                raise RuntimeError(f"{name} control did not reproduce its saved PQ.")
    write_json(run_dir / "filament_selector_validation.json", dict(
        metric=METRIC, inference="three-view TTA and Hann blending", min_candidate_area=MIN_CANDIDATE_AREA,
        training_images=len(training), calibration_images=len(cal_truth), validation_images=len(val_truth),
        configs=configs, calibration=sweeps, validation=results, predicted_roles=roles))
    for name, result in results.items():
        print(f"{name}: PQ {result['instances']['pq']:.6f}, "
              f"475–2,000 PQ {result['small_filaments']['475-2000']['pq']:.6f}", flush=True)
