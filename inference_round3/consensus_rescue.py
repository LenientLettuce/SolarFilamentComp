"""Test consensus-gated rescue of currently unclaimed candidate regions."""

from itertools import product

import numpy as np

from inference_round3.advanced import augment, grouped_predictions
from inference_round3.audit import CACHE, describe
from inference_round3.candidates import eligible_mid
from inference_round3.detector_study import cohort_frames, mix_with_context, mode_for
from inference_round3.edits import Anchors
from inference_round3.guided import apply, support
from inference_round3.lock import PRESET
from inference_round3.tune import fast_counts, precompute, qualify, raw_counts, reference
from inference_study.study import read, save


def rescue(areas, conflict, current, quality, detector, votes, rule):
    add = eligible_mid(areas) & ~current & (quality >= rule["quality"])
    add &= (detector >= rule["detector"]) & (votes >= rule["votes"])
    rank = quality + .45*detector
    candidates = np.flatnonzero(add)
    order = candidates[np.argsort(-rank[candidates], kind="stable")]
    result = current.copy()
    suppressed = conflict[current].any(axis=0)
    for index in order:
        if not suppressed[index]:
            result[index] = True
            suppressed |= conflict[index]
    return result


def main():
    choice = read(PRESET)["selection"]
    variant = choice["variant"]
    if choice["mode"] != "guided" or variant is None:
        raise ValueError("This follow-up requires the guided detector preset")
    frames = augment(cohort_frames(variant=variant))
    baseline = reference(frames)
    predictions = grouped_predictions(frames, mode_for(variant))
    if choice["blend"]:
        predictions = mix_with_context(predictions, frames, choice["blend"])
    scores = [p[:, 0] for p in predictions]
    detection = [support(f.features) for f in frames]
    anchors = [Anchors(f.areas, f.containment, f.sources, b) for f, b in zip(frames, baseline)]
    terms = [precompute(f) for f in frames]
    votes = [(f.features[:, -16:-2:2] > .50).sum(axis=1) for f in frames]
    keep = [apply(a, q, d, choice["result"]["rule"]) for a, q, d in zip(anchors, scores, detection)]
    locked = describe(sum(raw_counts(f, k) for f, k in zip(frames, keep)))
    rows = []
    for quality, detector, minimum_votes in product((.11,.15,.19,.23,.27,.31), (.14,.23,.32,.41,.50), (1,2,3,4)):
        rule = dict(quality=quality, detector=detector, votes=minimum_votes)
        total = np.zeros((5, 4))
        for f,a,k,q,d,v,term in zip(frames, anchors, keep, scores, detection, votes, terms):
            selected = rescue(f.areas, a.conflict, k, q, d, v, rule)
            total += fast_counts(selected, term)
        rows.append(dict(rule=rule, **describe(total)))
    rows.sort(key=lambda r: r["overall"]["pq"], reverse=True)
    save(CACHE / "consensus_rescue_development.json", rows)
    ref = read(PRESET)["round2_development"]
    best = next((r for r in rows if qualify(r, ref) and r["500_3000"]["tp"] > locked["500_3000"]["tp"]), None)
    for label, row in (("best", rows[0]), ("qualified with more mid-size matches", best)):
        print(label, None if row is None else (row["rule"], row["overall"], row["500_3000"]), flush=True)


if __name__ == "__main__":
    main()
