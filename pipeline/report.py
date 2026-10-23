"""Full-frame validation diagnostics and saved figures for the notebook."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from pycocotools import mask as mask_utils

from pipeline.data import TILE_SIZE, load_gray
from pipeline.metrics import metrics_from_counts, pixel_metrics

METRICS = ("dice", "iou", "precision", "recall", "false_positive_rate")
COLORS = np.array([[0.15, 0.9, 0.25], [1.0, 0.15, 0.1], [0.0, 0.8, 1.0]])


def union_rles(rles, shape):
    mask = np.zeros(shape, dtype=bool)
    for rle in rles:
        mask |= mask_utils.decode(rle).astype(bool)
    return mask


def ranked_examples(table, count=3):
    """Disjoint groups, where possible; 'average' is closest to median Dice.

    Stable filename ordering resolves tied scores. No image is repeated between
    groups, and small validation sets can leave a group empty.
    """
    ordered = table.sort_values(["dice", "file_name"], ascending=[False, True])
    n = len(ordered)
    if not n:
        return {"best": [], "average": [], "worst": []}
    count = max(1, min(int(count), max(1, n // 3)))
    best = ordered.head(count).file_name.tolist()
    remaining = ordered[~ordered.file_name.isin(best)]
    worst = remaining.tail(count).sort_values(["dice", "file_name"]).file_name.tolist()
    remaining = remaining[~remaining.file_name.isin(worst)].copy()
    remaining["distance"] = (remaining.dice - ordered.dice.median()).abs()
    average = remaining.sort_values(["distance", "file_name"]).head(count).file_name.tolist()
    return dict(best=best, average=average, worst=worst)


def validation_diagnostics(prob_maps, gt, predictions, post, out_dir, image_dir,
                           selection=None, examples=3):
    """Compare each prediction with every drawing separately, then pool counts.

    All full-frame pixels (including outside selected tiles) count. Annotators
    are never combined into a consensus mask. Instance metrics remain distinct
    from pixel precision/recall. Returns per-image metrics and pooled metrics.
    """
    from pipeline.evaluate import score

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drawing_rows, image_rows = [], []
    for name, drawings in gt.items():
        shape = prob_maps[name].shape
        pred = union_rles(predictions[name], shape)
        raw = np.asarray(prob_maps[name]) >= post["threshold"]
        file_rows = []
        for index, drawing in enumerate(drawings):
            target = union_rles(drawing, shape)
            row = dict(file_name=name, drawing_index=index, **pixel_metrics(pred, target),
                       **{f"raw_{k}": v for k, v in pixel_metrics(raw, target).items() if k in METRICS})
            if selection is not None:
                coverage = union_rles([selection[name]["coverage"]], shape)
                row["selected_gt_pixels"] = int(np.count_nonzero(coverage & target))
                row["gt_pixels"] = int(target.sum())
            file_rows.append(row)
            drawing_rows.append(row)
        counts = {key: sum(row[key] for row in file_rows) for key in ("tp", "fp", "fn", "tn")}
        instance = score({name: predictions[name]}, {name: drawings})
        instance.pop("matched_ious")
        row = dict(file_name=name, drawings=len(drawings), **metrics_from_counts(**counts),
                   predicted_instances=len(predictions[name]),
                   **{f"instance_{k}": v for k, v in instance.items()})
        if selection is not None:
            selected = sum(r["selected_gt_pixels"] for r in file_rows)
            total = sum(r["gt_pixels"] for r in file_rows)
            row.update(selected_tiles=len(selection[name]["coords"]),
                       selection_recall=selected / total if total else 0.0)
        image_rows.append(row)

    drawings_table, images_table = pd.DataFrame(drawing_rows), pd.DataFrame(image_rows)
    drawings_table.to_csv(out_dir / "per_drawing_metrics.csv", index=False)
    images_table.to_csv(out_dir / "per_image_metrics.csv", index=False)
    pooled = metrics_from_counts(**{key: sum(r[key] for r in drawing_rows) for key in ("tp", "fp", "fn", "tn")})
    summary = dict(pixel_micro=pooled,
                   pixel_macro={key: float(images_table[key].mean()) for key in METRICS},
                   files=len(images_table), drawings=len(drawings_table),
                   threshold=post["threshold"],
                   note="Full-frame postprocessed pixels; drawings scored separately. FPR=FP/(FP+TN).")
    if selection is not None:
        selected = sum(r["selected_gt_pixels"] for r in drawing_rows)
        total = sum(r["gt_pixels"] for r in drawing_rows)
        summary["selection_recall"] = selected / total if total else 0.0
    (out_dir / "pixel_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    groups = ranked_examples(images_table, examples)
    (out_dir / "ranked_examples.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    _summary_figure(images_table, pooled, out_dir)
    for group, names in groups.items():
        if names:
            _gallery(group, names, images_table, prob_maps, gt, predictions, out_dir, image_dir, selection)
            _gallery(group, names, images_table, prob_maps, gt, predictions, out_dir, image_dir, selection, zoom=True)
    print("Full-frame validation pixels: " + ", ".join(f"{k}={pooled[k]:.6f}" for k in METRICS))
    print("Per-image metrics and best/average/worst galleries:", out_dir)
    return images_table, summary


def _summary_figure(table, pooled, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for key in ("dice", "iou"):
        axes[0].hist(table[key], bins=np.linspace(0, 1, 21), alpha=0.6, label=key)
    axes[0].set(xlabel="Per-image score (all drawings)", ylabel="Images", title="Full-frame overlap distribution")
    axes[0].legend()
    for key in ("dice", "iou", "precision", "recall"):
        axes[1].plot(np.sort(table[key].to_numpy()), label=key)
    axes[1].set(xlabel="Images ordered separately by each metric", ylabel="Score", ylim=(0, 1.02), title="Performance across images")
    axes[1].legend()
    values = np.array([[pooled["tn"], pooled["fp"]], [pooled["fn"], pooled["tp"]]])
    normalized = values / np.maximum(values.sum(1, keepdims=True), 1)
    axes[2].imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for y, x in np.ndindex(2, 2):
        axes[2].text(x, y, f"{values[y, x]:,}\n{normalized[y, x]:.3%}", ha="center", va="center",
                     color="white" if normalized[y, x] > 0.5 else "black")
    axes[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Background", "Filament"],
                yticklabels=["Background", "Filament"], xlabel="Predicted", ylabel="Ground truth",
                title=f"Pixel confusion (row normalized)\nFPR={pooled['false_positive_rate']:.6f}")
    fig.tight_layout()
    fig.savefig(out_dir / "validation_summary.png", dpi=140)
    plt.close(fig)


def _gallery(group, names, table, prob_maps, gt, predictions, out_dir, image_dir, selection, zoom=False):
    fig, axes = plt.subplots(len(names), 5, figsize=(24, 4.9 * len(names)), squeeze=False)
    for axs, name in zip(axes, names):
        image = load_gray(Path(image_dir) / name)
        pred = union_rles(predictions[name], image.shape)
        target = union_rles(gt[name][0], image.shape)
        # Show the first actual annotator; rank uses counts over all annotators.
        errors = np.repeat(image[..., None], 3, axis=2).astype(np.float32) / 255
        for mask, color in zip((pred & target, pred & ~target, ~pred & target), COLORS):
            errors[mask] = 0.25 * errors[mask] + 0.75 * color
        axs[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        if selection is not None:
            for y, x in selection[name]["coords"]:
                axs[0].add_patch(Rectangle((x, y), TILE_SIZE, TILE_SIZE, fill=False, edgecolor="cyan", linewidth=0.4))
        axs[1].imshow(prob_maps[name], cmap="magma", vmin=0, vmax=1)
        axs[2].imshow(target, cmap="gray", vmin=0, vmax=1)
        axs[3].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axs[4].imshow(errors)
        metrics = table.set_index("file_name").loc[name]
        for ax, title in zip(axs, ("Input / selected tiles", "Probability (0–1)", "Ground truth: drawing 0", "Final prediction", "TP green / FP red / FN cyan")):
            ax.set_title(title)
            ax.axis("off")
        axs[0].set_title(f"{name}\nDice={metrics.dice:.3f}, IoU={metrics.iou:.3f}\n"
                         f"P={metrics.precision:.3f}, R={metrics.recall:.3f}, FPR={metrics.false_positive_rate:.6f}", fontsize=9)
        if zoom:
            # Inspect a 512px region around the 256px cell with the most error
            # pixels; for perfect masks, inspect the densest ground-truth cell.
            focus = pred != target
            if not focus.any():
                focus = target
            ys, xs = np.nonzero(focus)
            columns = int(np.ceil(image.shape[1] / TILE_SIZE))
            if len(ys):
                cell = np.bincount((ys // TILE_SIZE) * columns + xs // TILE_SIZE).argmax()
                row, col = divmod(int(cell), columns)
                cy, cx = (row + 0.5) * TILE_SIZE, (col + 0.5) * TILE_SIZE
            else:
                cy, cx = np.array(image.shape) / 2
            height, width = min(512, image.shape[0]), min(512, image.shape[1])
            y = int(np.clip(cy - height / 2, 0, image.shape[0] - height))
            x = int(np.clip(cx - width / 2, 0, image.shape[1] - width))
            for ax in axs:
                ax.set_xlim(x - 0.5, x + width - 0.5)
                ax.set_ylim(y + height - 0.5, y - 0.5)
    label = "Typical (closest to median Dice)" if group == "average" else group.capitalize()
    suffix = "details" if zoom else "predictions"
    detail = " (detail around errors)" if zoom else ""
    fig.suptitle(f"{label} validation predictions{detail} — ranked using all annotators; panels show drawing 0", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.5)
    fig.savefig(out_dir / f"{group}_{suffix}.png", dpi=150)
    plt.close(fig)


def training_curves(history_path, out_dir):
    table = pd.read_csv(history_path)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, key in zip(axes.flat, ("loss", *METRICS)):
        for phase in ("train", "val"):
            column = f"{phase}_{key}"
            if column in table:
                ax.plot(table.epoch, table[column], marker=".", label=phase)
        ax.set(xlabel="Epoch", ylabel=key, title=key.replace("_", " "))
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend()
    fig.suptitle("Tile metrics: mean Dice/IoU; pooled pixel precision, recall and FPR")
    fig.tight_layout()
    path = Path(out_dir) / "training_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
