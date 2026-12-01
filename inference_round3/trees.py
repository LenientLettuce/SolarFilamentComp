"""Small histogram gradient-boosted verifier for tabular candidate evidence."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from inference_round2.tune import split_folds
from inference_round3.advanced import augment, grouped_predictions
from inference_round3.audit import CACHE, describe
from inference_round3.edit_study import sweep
from inference_round3.evaluation import development
from inference_round3.source import source_frames
from inference_round3.tune import qualify, raw_counts, reference
from inference_round3.verifier import examples
from inference_study.study import save


N_BINS = 25


@dataclass
class Tree:
    feature: int
    split: int
    value: float
    left: "Tree | None" = None
    right: "Tree | None" = None


def bins(x, limits):
    return np.column_stack([np.searchsorted(edge, col, side="right") for edge, col in zip(limits, x.T)]).astype(np.uint8)


def grow(x, residual, weight, columns, depth=0):
    count = len(x)
    value = float(residual.sum() / (weight.sum() + 4.))
    if depth >= 4 or count < 48:
        return Tree(-1, -1, value)
    nc = x.shape[1]
    flattened = (x + N_BINS * np.arange(nc)).ravel()
    gradients = np.bincount(flattened, weights=np.repeat(residual, nc), minlength=nc*N_BINS).reshape(nc, N_BINS)
    weights = np.bincount(flattened, weights=np.repeat(weight, nc), minlength=nc*N_BINS).reshape(nc, N_BINS)
    left_g, left_h = gradients.cumsum(axis=1), weights.cumsum(axis=1)
    right_g, right_h = left_g[:, -1:] - left_g, left_h[:, -1:] - left_h
    improvement = left_g**2/(left_h+4.) + right_g**2/(right_h+4.)
    improvement[(left_h < 18) | (right_h < 18)] = -np.inf
    col, split = np.unravel_index(improvement.argmax(), improvement.shape)
    if not np.isfinite(improvement[col, split]) or improvement[col, split] <= residual.sum()*value + .006:
        return Tree(-1, -1, value)
    left = x[:, col] <= split
    return Tree(int(columns[col]), int(split), value,
                grow(x[left], residual[left], weight[left], columns, depth+1),
                grow(x[~left], residual[~left], weight[~left], columns, depth+1))


def predict_tree(tree, x):
    if tree.feature < 0 or not len(x):
        return np.full(len(x), tree.value, dtype=np.float32)
    go_left = x[:, tree.feature] <= tree.split
    result = np.empty(len(x), np.float32)
    result[go_left] = predict_tree(tree.left, x[go_left])
    result[~go_left] = predict_tree(tree.right, x[~go_left])
    return result


def fit(x, y, weights, seed, rounds=145):
    rng = np.random.default_rng(seed)
    limits = np.quantile(x, np.arange(1, N_BINS)/N_BINS, axis=0).T
    data = bins(x, limits)
    start = float(np.average(y, weights=weights))
    predictions = np.full(len(x), start, np.float32)
    trees = []
    for _ in range(rounds):
        rows = rng.choice(len(x), min(len(x), 12000), replace=False)
        columns = np.sort(rng.choice(x.shape[1], min(x.shape[1], 24), replace=False))
        tree = grow(data[np.ix_(rows, columns)].astype(np.int32),
                    ((y-predictions)*weights)[rows], weights[rows], columns)
        trees.append(tree)
        predictions += .06 * predict_tree(tree, data)
    return start, limits, trees


def predict(model, x):
    start, limits, trees = model
    data = bins(x, limits)
    values = np.full(len(x), start, np.float32)
    for tree in trees:
        values += .06 * predict_tree(tree, data)
    return np.clip(values, 0, 1)


def crossfit(frames, source=None):
    mode = "mixed" if source is not None else "dev"
    path = CACHE / f"oof_trees_{mode}.npz"
    if path.exists():
        with np.load(path) as data:
            return [data[f"q{i}"] for i in range(len(frames))]
    output = [None] * len(frames)
    for idx, fold in enumerate(split_folds(frames)):
        x, y, _ = examples([f for f in frames if f.name[:8] not in fold], max_source=5)
        weights = np.ones(len(x), np.float32)
        if source is not None:
            source_x, source_y, _ = source
            x, y = np.r_[x, source_x], np.r_[y, source_y]
            weights = np.r_[weights, np.full(len(source_x), .28, np.float32)]
        model = fit(x, y[:, 0], weights, 612+idx)
        for i, f in enumerate(frames):
            if f.name[:8] in fold:
                output[i] = predict(model, f.features)
        print(f"trees {mode} fold {idx+1}/5", flush=True)
    np.savez_compressed(path, **{f"q{i}": q for i, q in enumerate(output)})
    return output


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true")
    args = parser.parse_args()
    frames = augment(development())
    baseline = reference(frames)
    ref = describe(np.sum([raw_counts(f, b) for f, b in zip(frames, baseline)], axis=0))
    source = examples(augment(source_frames()), max_source=5) if args.source else None
    new = crossfit(frames, source)
    graph = grouped_predictions(frames, "graph")
    scores = [np.column_stack(((tree + model[:, 0])/2, model[:, 1:]))
              for tree, model in zip(new, graph)]
    rule_grid = (dict(add=a, add_large=b, drop=c, drop_large=d, margin=e,
                      swap_floor=1.1 if e == 1 else .20, extra=x)
                 for a,b,c,d,e,x in product((.22,.32,.42), (.14,.22,.30,.42), (0.,.08,.14,.19),
                                            (0.,.08,.14), (.10, .22, 1.), (True, False)))
    rows = sweep(frames, baseline, scores, rule_grid)
    name = "mixed" if args.source else "dev"
    save(CACHE / f"advanced_trees_{name}.json", rows)
    for label, row in (("best", rows[0]), ("qualified", next((r for r in rows if qualify(r, ref)), None))):
        print(label, row, flush=True)


if __name__ == "__main__":
    main()
