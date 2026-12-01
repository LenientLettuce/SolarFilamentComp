"""Attribute remaining errors in the locked rule on development frames only."""

import numpy as np

from inference_round3.advanced import augment, grouped_predictions
from inference_round3.audit import BANDS, CACHE, describe
from inference_round3.candidates import eligible_mid
from inference_round3.detector_study import cohort_frames, mix_with_context, mode_for
from inference_round3.edits import Anchors, edit
from inference_round3.evaluation import development
from inference_round3.guided import apply, support
from inference_round3.lock import PRESET
from inference_round3.tune import raw_counts, reference
from inference_study.study import read, save


def main():
    selection = read(PRESET)["selection"]
    mode, variant, blend = (selection[k] for k in ("mode", "variant", "blend"))
    rule = selection["result"]["rule"]
    frames = augment(development() if variant is None else cohort_frames(variant=variant))
    baseline = reference(frames)
    quality = grouped_predictions(frames, "transfer" if variant is None else mode_for(variant))
    if blend:
        quality = mix_with_context(quality, frames, blend)
    totals = np.zeros((len(BANDS)+1, 4))
    misses = np.zeros((3, 5), dtype=int)
    for frame, b, predicted in zip(frames, baseline, quality, strict=True):
        anchor = Anchors(frame.areas, frame.containment, frame.sources, b)
        q = predicted[:, 0]
        if mode == "guided":
            d = support(frame.features)
            keep = apply(anchor, q, d, rule)
        else:
            keep = edit(anchor, q, rule)
        totals += raw_counts(frame, keep)
        missed = eligible_mid(frame.truth_areas) & ~(frame.iou[keep] > .5).any(axis=0)
        protect = b & (~anchor.mid | (frame.areas < rule.get("guard_below", 0)))
        for annotation in np.flatnonzero(missed):
            band = np.searchsorted((1000, 2000), frame.truth_areas[annotation], side="right")
            iou = frame.iou[:, annotation]
            alternatives = eligible_mid(frame.areas) & (iou > .5)
            if not alternatives.any():
                reason = 0 if iou.max(initial=0) < .25 else 1
            else:
                eligible = alternatives & ~anchor.conflict[protect].any(axis=0)
                if not eligible.any():
                    reason = 2
                elif (~anchor.conflict[keep].any(axis=0) & eligible).any():
                    reason = 3
                else:
                    reason = 4
            misses[band, reason] += 1
    result = dict(development=describe(totals),
                  columns=["No candidate IoU at least 0.25", "No qualifying middle-size mask",
                           "Only qualifying masks conflict with protected predictions",
                           "Qualifying mask available without any current conflict",
                           "Qualifying mask conflicts with a current mid-size prediction"],
                  rows=["500–999", "1000–1999", "2000–3000"], counts=misses.tolist())
    save(CACHE / "locked_development_residuals.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
