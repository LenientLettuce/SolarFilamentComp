"""Cross-validate the verifier and lock an inference rule before confirmation."""

import argparse
from itertools import product

import numpy as np

from inference_round2.evaluation import DIR, counts, load_cohort, summarize
from inference_round2.verifier import BLEND, VERIFIERS, fit, inputs, predict_score, select
from inference_round2.views import CACHE
from inference_study.study import PROTOCOL, read, save


def split_folds(frames):
    dates = sorted({frame.name[:8] for frame in frames})
    np.random.default_rng(20261109).shuffle(dates)
    return [{date for date in dates[i::5]} for i in range(5)]


def score_folds(frames, folds, scope):
    values = {}
    for kind in VERIFIERS:
        path = CACHE / f"oof_{scope}_{kind}.npz"
        legacy = CACHE / f"oof_{scope}.npz"
        if path.exists() or (kind in BLEND and legacy.exists()):
            with np.load(path if path.exists() else legacy) as saved:
                values[kind] = [saved[f"{kind}_{i}"] for i in range(len(frames))]
            continue
        scores = [None] * len(frames)
        for j, fold in enumerate(folds, 1):
            train = [frame for frame in frames if frame.name[:8] not in fold]
            x, y, pairs = inputs(train, native_only=scope == "native", rank=kind == "pairwise")
            model = fit(x, y, 1109 + j, kind, pairs)
            for i, frame in enumerate(frames):
                if frame.name[:8] in fold:
                    scores[i] = predict_score(model, frame.bank.features)
            print(f"{scope} fold {j}/{len(folds)} {kind} fit on {len(x)} proposals", flush=True)
        np.savez_compressed(path, **{f"{kind}_{i}": value for i, value in enumerate(scores)})
        values[kind] = scores
    return values


def rules():
    for floor, score, small_shift, nms in product(
            (200, 300, 400), np.arange(.09, .361, .02), (-.06, -.02, .02, .06), (.55, .80)):
        yield dict(floor=floor, score=round(float(score), 3),
                   small_score=round(max(.05, float(score + small_shift)), 3), containment=nms)


def size_rules():
    levels = (.09, .13, .17, .21, .25, .29)
    for score, medium, small, nms in product(levels, levels, levels, (.40, .55)):
        yield dict(floor=200, score=score, medium_score=medium, small_score=small, containment=nms)


def evaluate_rules(frames, scopes, candidates):
    rows = []
    for scope, results in scopes.items():
        results["blend"] = [(a+b)/2 for a, b in zip(results["mlp"], results["additive"])]
        eligible = [frame.bank.native if scope == "native" else np.ones(len(frame.bank.areas), bool)
                    for frame in frames]
        for kind, predictions in results.items():
            for rule in candidates():
                masks = [select(frame.bank.areas, frame.containment, score, rule, valid)
                         for frame, score, valid in zip(frames, predictions, eligible)]
                summary = summarize(frames, [counts(frame, keep) for frame, keep in zip(frames, masks)])
                rows.append(dict(scope=scope, verifier=kind, rule=rule, **summary))
            print(f"finished tuning {scope} {kind}", flush=True)
    return sorted(rows, key=lambda row: row["pq"], reverse=True)


def choose(rows, baseline, first_round):
    small_matches = sum(first_round["matches_by_size"][:3])
    qualified = [row for row in rows if row["rule"]["floor"] == 200
                 and row["fp"] < baseline["fp"]
                 and row["pq"] > max(baseline["pq"], first_round["pq"])
                 and row["matches_by_size"][1] >= first_round["matches_by_size"][1] + 3
                 and sum(row["matches_by_size"][:3]) >= small_matches]
    if not qualified:
        raise ValueError("No setting met the tuning criteria")
    nearby = [row for row in qualified if row["pq"] >= qualified[0]["pq"] - .002]
    return min(nearby, key=lambda row: (row["fp"], -row["pq"], -row["matches_by_size"][1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true", help="Freeze the selected rule and fit the final verifier.")
    args = parser.parse_args()
    frames = load_cohort("tune")
    folds = split_folds(frames)
    baseline = summarize(frames, [counts(frame, frame.bank.baseline) for frame in frames])
    unrestricted = summarize(frames, [counts(frame, frame.bank.unrestricted) for frame in frames])
    oracle = summarize(frames, [counts(frame, (frame.iou > .5).any(axis=1)) for frame in frames])
    rows_path = CACHE / "tuning_grid_v2.json"
    if rows_path.exists():
        rows = read(rows_path)
    else:
        scopes = {scope: score_folds(frames, folds, scope) for scope in ("native", "full")}
        rows = evaluate_rules(frames, scopes, rules)
        save(rows_path, rows)
    size_path = CACHE / "size_tuning_grid_v2.json"
    if size_path.exists():
        rows.extend(read(size_path))
    else:
        scopes = {scope: score_folds(frames, folds, scope) for scope in ("native", "full")}
        size_rows = evaluate_rules(frames, scopes, size_rules)
        save(size_path, size_rows)
        rows.extend(size_rows)
    rows.sort(key=lambda row: row["pq"], reverse=True)
    from inference_round2.prior import tune_baseline

    first_round = tune_baseline()
    winner = choose(rows, baseline, first_round)
    print("baseline", baseline, flush=True)
    print("200-pixel cutoff only", unrestricted, flush=True)
    print("oracle match coverage by size", oracle["matches_by_size"], flush=True)
    print("first round", first_round, flush=True)
    print("selected", winner, flush=True)
    print("best PQ", rows[0], flush=True)
    if args.lock:
        from hashlib import sha256
        import torch

        preset = DIR / "preset.json"
        if preset.exists():
            raise FileExistsError("A confirmation preset has already been locked")
        artifacts = {}
        for kind in BLEND if winner["verifier"] == "blend" else (winner["verifier"],):
            x, y, pairs = inputs(frames, native_only=winner["scope"] == "native", rank=kind == "pairwise")
            model = fit(x, y, 1109, kind, pairs)
            file = DIR / f"verifier_{kind}.pt"
            torch.save(model.state_dict(), file)
            artifacts[file.name] = sha256(file.read_bytes()).hexdigest()
        save(preset, dict(selection=winner, baseline=baseline, cutoff_only=unrestricted, first_round=first_round,
                          checkpoint_sha256=read(PROTOCOL)["checkpoint_sha256"], artifacts=artifacts,
                          folds=[sorted(fold) for fold in folds],
                          split_audit=read(CACHE / "split_audit.json")))


if __name__ == "__main__":
    main()

