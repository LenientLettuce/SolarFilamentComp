"""Compare cross-view graph, frozen embedding, and transfer verifier variants."""

import argparse
from itertools import product

import numpy as np

from inference_round2.tune import split_folds
from inference_round3.audit import CACHE, describe
from inference_round3.candidates import graph_features
from inference_round3.edit_study import sweep
from inference_round3.evaluation import development
from inference_round3.source import source_frames
from inference_round3.tune import qualify, raw_counts, reference
from inference_round3.verifier import examples, fit, score
from inference_study.study import read, save


def augment(frames):
    for f in frames:
        graph = graph_features(f.areas, f.containment, f.sources)
        f.features = np.column_stack((f.features, graph))
    return frames


def fit_models(frames, index, mode, source=None):
    max_source = 7 if mode.startswith("detector_") else 6 if mode in ("probe", "detector") else 5
    data = examples(frames, max_source=max_source, group_weight=mode in ("weighted", "weighted_transfer"))
    return [fit(data, 2811+index, epochs=62, ranking=.38, pretrain=source),
            fit(data, 42811+index, epochs=53, ranking=.15, pretrain=source)]


def grouped_predictions(frames, mode, source=None):
    path = CACHE / f"oof_{mode}_v2.npz"
    if path.exists():
        with np.load(path) as saved:
            return [saved[f"q{i}"] for i in range(len(frames))]
    predictions = [None] * len(frames)
    for j, fold in enumerate(split_folds(frames)):
        training = [f for f in frames if f.name[:8] not in fold]
        models = fit_models(training, j, mode, source)
        for i, frame in enumerate(frames):
            if frame.name[:8] in fold:
                predictions[i] = np.mean([score(model, frame.features) for model in models], axis=0)
        print(f"{mode} fold {j+1}/5", flush=True)
    np.savez_compressed(path, **{f"q{i}": q for i, q in enumerate(predictions)})
    return predictions


def size_rules():
    for add, add_large, drop, drop_large, margin, extra in product(
            (.23, .33, .43), (.16, .23, .33, .43), (.00, .10, .16, .21), (.00, .09, .16),
            (.09, .20, 1.0), (True, False)):
        yield dict(add=add, add_large=add_large, drop=drop, drop_large=drop_large,
                   margin=margin, swap_floor=1.1 if margin == 1 else .20, extra=extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("graph", "probe", "transfer", "weighted", "weighted_transfer"))
    parser.add_argument("--blend", action="store_true")
    args = parser.parse_args()
    frames = augment(development(use_probe=args.mode == "probe"))
    baseline = reference(frames)
    ref = describe(np.sum([raw_counts(f, b) for f, b in zip(frames, baseline)], axis=0))
    source = None
    if args.mode in ("transfer", "weighted_transfer"):
        files = source_frames()
        if len(files) != 80:
            raise ValueError("Generate all 80 fitting frames first")
        source = examples(augment(files), max_source=5, group_weight=args.mode == "weighted_transfer")
    predictions = grouped_predictions(frames, args.mode, source)
    if args.blend:
        from inference_round3.ensemble import blend_scores, old_scores
        anchors = old_scores(frames, "probe" if args.mode == "probe" else "common")
        predictions = [blend_scores(new, old, .35) for new, old in zip(predictions, anchors)]
    suffix = "_blend" if args.blend else ""
    path = CACHE / f"advanced_{args.mode}{suffix}.json"
    rows = read(path) if path.exists() else sweep(frames, baseline, predictions, size_rules())
    save(path, rows)
    for desc, row in (("highest PQ", rows[0]), ("qualifying", next((r for r in rows if qualify(r, ref)), None))):
        if row:
            print(desc, row["rule"], {k: row[k] for k in ("overall", "500_3000", "under_500", "over_3000")}, flush=True)
        else:
            print(desc, None, flush=True)


if __name__ == "__main__":
    main()
