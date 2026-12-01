"""Evaluate instance selection by predicted area with fixed MOAB checkpoints."""

import argparse
from pathlib import Path

from MOAB.memory import limit_working_set


def fuse(members, anchor_name, large_source):
    import numpy as np
    from pycocotools import mask as rle

    from pipeline.evaluate import rle_areas
    from pipeline.submission import disjoint_rles

    anchor = members[anchor_name]
    if not anchor:
        return []
    areas = rle_areas(anchor)
    preferences = np.where(areas <= 2000, "small", np.where(areas >= 2500, large_source, "base"))
    result = anchor.copy()
    replaced = []
    for source in dict.fromkeys(preferences):
        candidates = members[source]
        if source == anchor_name or not candidates:
            continue
        slots = np.flatnonzero(preferences == source)
        overlaps = rle.iou([anchor[index] for index in slots], candidates, [0] * len(candidates))
        rows, columns = np.nonzero(overlaps >= .5)
        order = np.argsort(-overlaps[rows, columns], kind="stable")
        used = set()
        for match in order:
            slot, candidate = int(slots[rows[match]]), int(columns[match])
            if slot in replaced or candidate in used:
                continue
            result[slot] = candidates[candidate]
            replaced.append(slot)
            used.add(candidate)
    unchanged = [index for index in range(len(anchor)) if index not in replaced]
    return disjoint_rles(result, replaced + unchanged) if replaced else result


def add_small_proposals(incumbent, expert, *, keep_unmatched, min_area):
    """Let small-expert masks enter without needing a matching base detection."""
    import numpy as np
    from pycocotools import mask as rle

    from pipeline.evaluate import rle_areas
    from pipeline.submission import disjoint_rles

    def in_band(area):
        return 475 <= area <= 2000

    def duplicates(candidates, reference):
        if not candidates or not reference:
            return np.zeros(len(candidates), dtype=bool)
        candidate_area = rle_areas(candidates)[:, None]
        reference_area = rle_areas(reference)[None, :]
        iou = rle.iou(candidates, reference, [0] * len(reference))
        overlap = np.rint(iou * (candidate_area + reference_area) / (1 + iou))
        return (overlap >= .5 * np.minimum(candidate_area, reference_area)).any(axis=1)

    protected, in_band_incumbent = [], []
    for mask in incumbent:
        (in_band_incumbent if in_band(int(rle.area(mask))) else protected).append(mask)
    specialist = [mask for mask in expert if in_band(int(rle.area(mask)))]
    specialist = [mask for mask, duplicate in zip(specialist, duplicates(specialist, protected), strict=True)
                  if not duplicate]
    extras = []
    if keep_unmatched:
        extras = [mask for mask, duplicate in zip(in_band_incumbent, duplicates(in_band_incumbent, specialist), strict=True)
                  if not duplicate]
    combined = [*protected, *specialist, *extras]
    disjoint = disjoint_rles(combined, range(len(combined)))
    # Keep incumbent out-of-band masks as supplied and recheck the cutoff after trimming new masks.
    return [*protected, *(mask for mask in disjoint[len(protected):] if int(rle.area(mask)) >= min_area)]


def small_pq(predictions, truth):
    """Attribute each match to its annotation and each false positive to its own area."""
    import numpy as np
    from pycocotools import mask as rle

    from pipeline.evaluate import IOU_THRESHOLD, overlap_ious, rle_areas

    bands = {"100-474": (100, 474), "475-2000": (475, 2000), "100-2000": (100, 2000)}
    results = {name: dict(tp=0, fp=0, fn=0, iou_sum=0.) for name in bands}
    for filename, drawings in truth.items():
        predictions_for_frame = predictions[filename]
        areas_p = rle_areas(predictions_for_frame) if predictions_for_frame else np.empty(0)
        for drawing in drawings:
            if not drawing:
                continue
            areas_g = rle_areas(drawing)
            if predictions_for_frame:
                raw = rle.iou(predictions_for_frame, drawing, [0] * len(drawing))
                intersections = np.rint(raw * (areas_p[:, None] + areas_g[None, :]) / (1 + raw))
                ious = overlap_ious(intersections, areas_p, areas_g)
            else:
                ious = np.zeros((0, len(drawing)), dtype=np.float32)
            hits = ious > IOU_THRESHOLD
            for name, (low, high) in bands.items():
                selected = (areas_g >= low) & (areas_g <= high)
                matched = hits[:, selected]
                row = results[name]
                row["tp"] += int(matched.sum())
                row["fp"] += int((~hits.any(axis=1) & (areas_p >= low) & (areas_p <= high)).sum())
                row["fn"] += int((~matched.any(axis=0)).sum())
                row["iou_sum"] += float(ious[:, selected][matched].sum(dtype=np.float64))
    for row in results.values():
        denominator = row["tp"] + .5 * (row["fp"] + row["fn"])
        row["pq"] = row["iou_sum"] / denominator if denominator else 0.
    return results


def evaluate(run_dir, *, tta_hann=False, small_proposals=False, output=None):
    limit_working_set()
    import numpy as np
    import torch

    from MOAB.ensemble import (MaskGate, as_instances, evaluate_pixels, member_logits,
                               selected_indices, three_view_probabilities, truth_for)
    from MOAB.routing import COORDS, STRIDE, DrawingTargets, TileRouter, crop
    from MOAB.segmenters import load_models
    from MOAB.storage import read_json, write_json
    from pipeline import data
    from pipeline.evaluate import METRIC, score
    from pipeline.predict import blend_window

    torch.set_num_threads(2)
    device = torch.device("cuda")
    manifest = read_json(run_dir / "run.json")
    postprocess = read_json(run_dir / "postprocess.json")["winner"]
    saved = torch.load(run_dir / "router.pth", map_location=device, weights_only=True)
    router = TileRouter().to(device).eval()
    router.load_state_dict(saved["model"])
    gate = MaskGate().to(device, memory_format=torch.channels_last).eval()
    gate.load_state_dict(torch.load(run_dir / "gate.pth", map_location=device, weights_only=True))
    models = load_models(run_dir, device)
    for model in models:
        model.to(memory_format=torch.channels_last)
    batch_size = manifest["settings"]["batch_size"]
    targets = DrawingTargets(data.load_coco())
    model_names = ("base", "small", "large", "gate")
    choices = {
        "base_anchor_large_expert": ("base", "large"),
        "base_anchor_base_large": ("base", "base"),
        "small_anchor_large_expert": ("small", "large"),
        "small_anchor_base_large": ("small", "base"),
    }
    window = blend_window(data.TILE_SIZE, STRIDE) if tta_hann else 1

    @torch.inference_mode()
    def infer(filename):
        image = data.load_gray(data.TRAIN_IMAGES / filename)
        coords = [COORDS[index] for index in selected_indices(router, saved["threshold"], image, device)]
        total = np.zeros((len(model_names), *image.shape), np.float32)
        votes = np.zeros(image.shape, np.float32)
        for offset in range(0, len(coords), batch_size):
            chunk = coords[offset:offset + batch_size]
            patches = np.stack([crop(image, coord) for coord in chunk])
            pixels, logits = member_logits(models, patches, device)
            member_prob = logits.sigmoid()
            gate_logits = logits.clamp(-20, 20)
            if tta_hann:
                member_prob = three_view_probabilities(models, patches, device, member_prob)
                gate_logits = torch.logit(member_prob, eps=1e-7)
            masks = torch.cat((member_prob, gate(pixels, gate_logits)), dim=1)
            for coord, probability in zip(chunk, masks.cpu().numpy(), strict=True):
                crop(total, coord)[:] += probability * window
                crop(votes, coord)[:] += window
        np.divide(total, votes, out=total, where=votes > 0)
        return {name: as_instances(probability, **postprocess)
                for name, probability in zip(model_names, total, strict=True)}

    previous_report = run_dir / "size_fusion_validation.json"
    if tta_hann and previous_report.is_file():
        winner = read_json(previous_report)["selected_rule"]
        rule_selection = dict(selected_from=previous_report.name)
        print(f"Evaluating the previously calibrated size rule with TTA and Hann: {winner}", flush=True)
    else:
        calibration_files = manifest["cohorts"]["calibration"]
        calibration = {name: {} for name in (*model_names, *choices)}
        for filename in calibration_files:
            members = infer(filename)
            for name, predictions in calibration.items():
                predictions[filename] = fuse(members, *choices[name]) if name in choices else members[name]
        calibration_truth = truth_for(targets, calibration_files)
        calibration_pq = {name: score(predictions, calibration_truth)["pq"]
                          for name, predictions in calibration.items()}
        calibration_small = {name: small_pq(predictions, calibration_truth)["100-2000"]["pq"]
                             for name, predictions in calibration.items()}
        winner = max(choices, key=lambda name: (calibration_small[name], calibration_pq[name]))
        rule_selection = dict(calibration_files=len(calibration_files), calibration_pq=calibration_pq,
                              calibration_small_pq=calibration_small)
        print(f"Best size rule on calibration: {winner}, small PQ {calibration_small[winner]:.6f}", flush=True)

    files = manifest["cohorts"]["val"]
    policies = {"add_small_proposals": True, "small_controls_band": False} if small_proposals else {}
    if policies:
        tune_files = manifest["cohorts"]["calibration"]
        calibration = {name: {} for name in (winner, *policies)}
        for filename in tune_files:
            members = infer(filename)
            incumbent = fuse(members, *choices[winner])
            calibration[winner][filename] = incumbent
            for name, keep_unmatched in policies.items():
                calibration[name][filename] = add_small_proposals(
                    incumbent, members["small"], keep_unmatched=keep_unmatched, min_area=postprocess["min_area"])
        calibration_truth = truth_for(targets, tune_files)
        proposal_calibration = {
            name: dict(pq=score(predictions, calibration_truth)["pq"],
                       band_pq=small_pq(predictions, calibration_truth)["475-2000"]["pq"])
            for name, predictions in calibration.items()
        }
        policy = max(policies, key=lambda name: (proposal_calibration[name]["band_pq"],
                                                proposal_calibration[name]["pq"]))
        rule_selection.update(proposal_calibration=proposal_calibration, selected_proposal_policy=policy)
        print(f"Best new policy on calibration: {policy}, 475–2,000 PQ "
              f"{proposal_calibration[policy]['band_pq']:.6f}", flush=True)
    validation = {name: {} for name in (*model_names, winner, *policies)}
    for index, filename in enumerate(files, 1):
        members = infer(filename)
        for name in model_names:
            validation[name][filename] = members[name]
        incumbent = fuse(members, *choices[winner])
        validation[winner][filename] = incumbent
        for name, keep_unmatched in policies.items():
            validation[name][filename] = add_small_proposals(
                incumbent, members["small"], keep_unmatched=keep_unmatched, min_area=postprocess["min_area"])
        if index % 20 == 0 or index == len(files):
            print(f"Evaluated {index}/{len(files)} validation frames", flush=True)
    truth = truth_for(targets, files)
    scores = {name: dict(instances=score(predictions, truth), pixels=evaluate_pixels(predictions, truth),
                         small_filaments=small_pq(predictions, truth))
              for name, predictions in validation.items()}
    if tta_hann:
        control_reports = {"base": ("tta_hann_validation.json", "base"),
                           "gate": ("ensemble_tta_hann_validation.json", "ensemble")}
        for name, (path, key) in control_reports.items():
            control = run_dir / path
            if control.is_file():
                saved_pq = read_json(control)["models"][key]["tta_hann"]["pq"]
                if abs(scores[name]["instances"]["pq"] - saved_pq) > 1e-5:
                    raise RuntimeError(f"The {name} TTA and Hann control did not reproduce the saved PQ.")
    else:
        control = run_dir / "validation.json"
        if control.is_file() and abs(scores["gate"]["instances"]["pq"] - read_json(control)["instances"]["pq"]) > 1e-5:
            raise RuntimeError("The grouped control did not reproduce the saved validation PQ.")
    evaluation = "small_proposals" if small_proposals else "size_fusion"
    suffix = "_tta_hann" if tta_hann else ""
    filename = f"{evaluation}{suffix}_validation.json"
    report_path = output if output is not None else run_dir / filename
    write_json(report_path, dict(
        metric=METRIC, inference="three-view TTA with Hann blending" if tta_hann else "single pass with uniform blending",
        postprocess=postprocess, validation_files=len(files), selected_rule=winner, validation=scores, **rule_selection))
    for name, result in scores.items():
        print(f"{name}: PQ {result['instances']['pq']:.6f}, pixel IoU {result['pixels']['iou']:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tta-hann", action="store_true",
                        help="Give all checkpoints three-view TTA and Hann blending before applying the size rule.")
    parser.add_argument("--small-proposals", action="store_true",
                        help="Compare two policies that accept detections from the small expert directly.")
    parser.add_argument("--output", type=Path, help="Save a fresh report without replacing prior results.")
    args = parser.parse_args()
    evaluate(args.run_dir.resolve(), tta_hann=args.tta_hann, small_proposals=args.small_proposals,
             output=args.output)
