"""Day-grouped verifier and selection development for mid-size filaments."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from inference_round2.evaluation import load_cohort
from inference_round2.predict import PRESET as PRIOR_PRESET
from inference_round2.tune import score_folds, split_folds
from inference_round2.verifier import select
from inference_round3.audit import BANDS, CACHE, band_counts, describe
from inference_round3.evaluation import development
from inference_round3.verifier import examples, fit, mid_selection, score
from inference_study.study import PROTOCOL, read, save


DIR = Path(__file__).resolve().parent
LOCKED = DIR / "preset.json"


def reference(frames):
    old = load_cohort("tune")
    models = score_folds(old, split_folds(old), "native")
    rule = read(PRIOR_PRESET)["selection"]["rule"]
    keeps = []
    for a, b, quality in zip(frames, old, models["pairwise"], strict=True):
        assert a.name == b.name
        assert np.array_equal(a.areas[:a.original], b.bank.areas[b.bank.native])
        keep = select(b.bank.areas, b.containment, quality, rule, b.bank.native)[b.bank.native]
        keeps.append(np.r_[keep, np.zeros(len(a.areas)-a.original, dtype=bool)])
    return keeps


def oof_scores(frames, folds):
    cached = CACHE / "oof_v1.npz"
    if cached.exists():
        with np.load(cached) as data:
            return [data[f"s{i}"] for i in range(len(frames))]
    output = [None] * len(frames)
    for idx, fold in enumerate(folds):
        train = [f for f in frames if f.name[:8] not in fold]
        data = examples(train, max_source=5)
        models = [fit(data, 931+idx, ranking=.40), fit(data, 10931+idx, ranking=.12, epochs=65)]
        for i, frame in enumerate(frames):
            if frame.name[:8] in fold:
                output[i] = np.mean([score(model, frame.features) for model in models], axis=0)
        print(f"mid verifier fold {idx+1}/{len(folds)} ({len(data[0])} candidates)", flush=True)
    np.savez_compressed(cached, **{f"s{i}": value for i, value in enumerate(output)})
    return output


def raw_counts(frame, keep):
    return band_counts(frame.iou[keep], frame.areas[keep], frame.truth_areas, frame.drawing_sizes)


def precompute(frame):
    # Additive TP/FP/IoU terms and a set union for unmatched ground-truth masks.
    hit = frame.iou > .5
    sizes = np.searchsorted(BANDS, frame.truth_areas, side="right")
    pred_sizes = np.searchsorted(BANDS, frame.areas, side="right")
    by_draw = np.split(hit, frame.drawing_sizes.cumsum()[:-1], axis=1)
    fp = np.sum([~part.any(axis=1) for part in by_draw if part.shape[1]], axis=0)
    onehot = np.eye(len(BANDS) + 1)
    tp = hit @ onehot[sizes]
    quality = (frame.iou * hit) @ onehot[sizes]
    extras = fp[:, None] * onehot[pred_sizes]
    return hit, onehot[sizes], tp, extras, quality


def fast_counts(keep, terms):
    hit, truth_bins, tp, fp, quality = terms
    fn = (~hit[keep].any(axis=0)) @ truth_bins
    return np.column_stack((tp[keep].sum(axis=0), fp[keep].sum(axis=0), fn, quality[keep].sum(axis=0)))


def rules():
    scores = (.10, .14, .18, .22, .26, .30)
    for small, large, overlap, bonus, source, replace in product(
            scores, scores, (.40, .60), (0., .035), (0, 5), (False, True)):
        yield dict(score_small_mid=small, score_large_mid=large, overlap=overlap,
                   bonus=bonus, max_source=source, replace=replace)


def sweep(frames, scores, baseline):
    terms = [precompute(f) for f in frames]
    for f, keep, term in zip(frames, baseline, terms):
        np.testing.assert_allclose(raw_counts(f, keep), fast_counts(keep, term))
    rows = []
    for rule in rules():
        total = np.zeros((5, 4))
        for f, s, b, term in zip(frames, scores, baseline, terms):
            keep = mid_selection(f.areas, f.containment, f.sources, s[:, 0], b, rule)
            total += fast_counts(keep, term)
        rows.append(dict(rule=rule, **describe(total)))
    return sorted(rows, key=lambda row: row["overall"]["pq"], reverse=True)


def qualify(row, reference):
    return (row["under_500"]["pq"] >= reference["under_500"]["pq"] - .01
            and row["over_3000"]["pq"] >= reference["over_3000"]["pq"] - .01
            and row["500_3000"]["recall"] >= reference["500_3000"]["recall"]
            and row["500_3000"]["precision"] >= reference["500_3000"]["precision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    frames = development()
    folds = split_folds(frames)
    baseline = reference(frames)
    ref = describe(np.sum([raw_counts(f, b) for f, b in zip(frames, baseline)], axis=0))
    cache = CACHE / "tune_v1.json"
    if cache.exists():
        rows = read(cache)
    else:
        scores = oof_scores(frames, folds)
        rows = sweep(frames, scores, baseline)
        save(cache, rows)
    for key in ("overall", "500_3000", "under_500", "over_3000"):
        print("reference", key, ref[key], flush=True)
    oracle = np.zeros((len(BANDS)+1, 2), dtype=int)
    for f in frames:
        bins = np.searchsorted(BANDS, f.truth_areas, side="right")
        for column, can in enumerate((f.sources == 0, np.ones(len(f.areas), bool))):
            np.add.at(oracle[:, column], bins, (f.iou[can] > .5).any(axis=0))
    print("oracle native vs expanded", oracle.tolist(), flush=True)
    eligible = [row for row in rows if qualify(row, ref)]
    print("unconstrained best", rows[0], flush=True)
    if not eligible:
        raise ValueError("No setting preserved other size bins and improved target precision and recall")
    winner = eligible[0]
    print("selected", winner, flush=True)
    if args.lock:
        if LOCKED.exists():
            raise FileExistsError("Round-three preset is already locked")
        models = []
        data = examples(frames, max_source=5)
        for index, (seed, ranking, epochs) in enumerate(((931, .40, 85), (10931, .12, 65))):
            path = DIR / f"mid_verifier_{index}.pt"
            torch.save(fit(data, seed, epochs, ranking).state_dict(), path)
            models.append(dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest()))
        save(LOCKED, dict(selected=winner, baseline=ref, models=models, oracle=oracle.tolist(),
                          checkpoint_sha256=read(PROTOCOL)["checkpoint_sha256"],
                          reference_preset_sha256=sha256(PRIOR_PRESET.read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
