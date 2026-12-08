"""Plotting helpers that do not perform model inference or data loading."""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

from numpy.typing import ArrayLike, NDArray
from typing import Any, Sequence


def _save_figure(fig: Any, save_path: str | Path | None, dpi: int) -> None:
    if save_path is None:
        return
    destination = Path(save_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")


def plot_segmentation_samples(
    images: Sequence[ArrayLike] | NDArray,
    ground_truth: Sequence[ArrayLike] | NDArray,
    predictions: Sequence[ArrayLike] | NDArray,
    probabilities: Sequence[ArrayLike] | NDArray | None = None,
    *,
    indices: Sequence[int] | None = None,
    max_samples: int = 4,
    save_path: str | Path | None = None,
    dpi: int = 160,
) -> tuple[Any, Any]:
    """Plot RGB images, ground-truth masks, predicted masks, and optional scores.

    Inputs are image/mask arrays already prepared by the caller. This function
    deliberately does not load datasets, extract features, or run inference.
    """
    image_list = list(images)
    truth_list = list(ground_truth)
    prediction_list = list(predictions)
    probability_list = None if probabilities is None else list(probabilities)
    lengths = [len(image_list), len(truth_list), len(prediction_list)]
    if probability_list is not None:
        lengths.append(len(probability_list))
    if len(set(lengths)) != 1:
        raise ValueError(
            f"Images, masks, predictions, and probabilities must align; got lengths {lengths}."
        )
    n_items = lengths[0]
    if n_items == 0:
        raise ValueError("At least one aligned image/mask/prediction is required.")
    if max_samples < 1:
        raise ValueError("max_samples must be positive.")
    n_rows = min(n_items, max_samples)
    if indices is not None and len(indices) < n_rows:
        raise ValueError("indices must contain at least one index per plotted sample.")
    n_cols = 4 if probability_list is not None else 3

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 3.25 * n_rows),
        squeeze=False,
    )
    headings = ["Image", "Ground truth"]
    if probability_list is not None:
        headings.append("Foreground probability")
    headings.append("Prediction")

    for row in range(n_rows):
        image = np.asarray(image_list[row])
        truth = np.asarray(truth_list[row])
        prediction = np.asarray(prediction_list[row])
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Image at row {row} must have shape (H, W, 3).")
        if truth.shape != prediction.shape or truth.shape != image.shape[:2]:
            raise ValueError(
                f"Image, ground truth, and prediction shapes differ at row {row}."
            )

        axes[row, 0].imshow(image)
        axes[row, 1].imshow(truth, cmap="gray", vmin=0, vmax=1)
        if probability_list is not None:
            probability = np.asarray(probability_list[row])
            if probability.shape != truth.shape:
                raise ValueError(f"Probability map shape differs at row {row}.")
            axes[row, 2].imshow(probability, cmap="gray", vmin=0, vmax=1)
        axes[row, 3].imshow(prediction, cmap="gray", vmin=0, vmax=1)

        sample_label = (
            f"Image {indices[row]}" if indices is not None else f"Sample {row + 1}"
        )
        axes[row, 0].set_ylabel(sample_label)
        for col in range(n_cols):
            axes[row, col].axis("off")

    for col, title in enumerate(headings):
        axes[0, col].set_title(title)

    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes


def plot_classifier_performance(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike | None = None,
    *,
    class_names: Sequence[str] = ("background", "foreground"),
    save_path: str | Path | None = None,
    dpi: int = 160,
) -> tuple[Any, Any]:
    """Plot normalized confusion matrix and optional ROC/precision-recall curves."""
    truth = np.asarray(y_true).ravel()
    prediction = np.asarray(y_pred).ravel()
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have matching shapes.")

    has_scores = y_proba is not None and np.unique(truth).size == 2
    n_cols = 3 if has_scores else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5), squeeze=False)
    axis = axes[0]

    ConfusionMatrixDisplay.from_predictions(
        truth,
        prediction,
        labels=[0, 1],
        display_labels=list(class_names),
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        ax=axis[0],
        colorbar=False,
    )
    axis[0].set_title("Normalized confusion matrix")

    if has_scores:
        scores = np.asarray(y_proba).ravel()
        if scores.shape != truth.shape:
            raise ValueError("y_proba must match y_true.")
        RocCurveDisplay.from_predictions(truth, scores, ax=axis[1])
        axis[1].set_title("ROC curve")
        PrecisionRecallDisplay.from_predictions(truth, scores, ax=axis[2])
        axis[2].set_title("Precision-recall curve")

    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes


def plot_metric_comparison(
    runs: dict[str, dict[str, float | int | None]],
    metrics: Sequence[str] = ("iou", "dice", "precision", "recall"),
    *,
    save_path: str | Path | None = None,
    dpi: int = 160,
) -> tuple[Any, Any]:
    """Create a grouped bar chart comparing runs across named metrics."""
    run_names = list(runs)
    available = [
        metric
        for metric in metrics
        if any(runs[name].get(metric) is not None for name in run_names)
    ]
    if not run_names or not available:
        raise ValueError("No run metrics are available for comparison.")

    values = np.array(
        [
            [
                np.nan if runs[run].get(metric) is None else float(runs[run][metric])
                for metric in available
            ]
            for run in run_names
        ]
    )

    fig, ax = plt.subplots(figsize=(max(7, len(available) * 1.8), 4.8))
    x = np.arange(len(available))
    width = 0.8 / len(run_names)

    for i, run_name in enumerate(run_names):
        offset = (i - (len(run_names) - 1) / 2) * width
        ax.bar(
            x + offset,
            values[i, :],
            width,
            label=run_name,
        )

    ax.set_xticks(x, available)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Segmentation metric comparison")
    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, ax


def plot_sample_patches(
    images: Sequence[ArrayLike],
    labels: Sequence[ArrayLike],
    target_class_ids: Sequence[int],
    patch_size: int,
    *,
    ignore_index: int | None = 0,
    class_names: Sequence[str] = ("not floor", "floor"),
    seed: int = 0,
    save_path: str | Path | None = None,
    dpi: int = 160,
) -> tuple[Any, Any]:
    """One row per image: image with boxes, two floor and two not-floor patches"""
    rng = np.random.default_rng(seed)
    r = patch_size // 2
    n = len(images)
    fig, axes = plt.subplots(n, 5, figsize=(15, 3 * n), squeeze=False)

    for i, (image, lab) in enumerate(zip(images, labels)):
        image, lab = np.asarray(image), np.asarray(lab)
        height, width = lab.shape
        is_target = np.isin(lab, target_class_ids)

        valid = np.zeros(lab.shape, dtype=bool)
        valid[r : height - r, r : width - r] = True
        if ignore_index is not None:
            valid &= lab != ignore_index

        axes[i, 0].imshow(image)
        axes[i, 0].axis("off")

        for cls, color in ((1, "red"), (0, "deepskyblue")):
            candidates = np.flatnonzero(valid & (is_target == bool(cls)))
            if candidates.size == 0:
                continue

            # Sample two distinct patches whenever possible
            selected = rng.choice(
                candidates,
                size=min(2, candidates.size),
                replace=False,
            )

            for j, candidate in enumerate(selected):
                row, col = np.unravel_index(candidate, lab.shape)
                window = (
                    slice(row - r, row + r + 1),
                    slice(col - r, col + r + 1),
                )

                axes[i, 0].add_patch(
                    Rectangle(
                        (col - r - 0.5, row - r - 0.5),
                        patch_size,
                        patch_size,
                        fill=False,
                        edgecolor=color,
                        linewidth=1,
                    )
                )

                patch_ax = axes[i, 1 + cls * 2 + j]
                patch_ax.imshow(image[window], interpolation="nearest")
                patch_ax.axis("off")
                patch_ax.set_title(f"{class_names[cls]} patch {j + 1}", color=color)

        for ax in axes[i, 1:]:
            ax.axis("off")

    axes[0, 0].set_title("Image")
    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes


def plot_training_history(
    history: dict[str, Sequence[float]],
    figsize: tuple[float, float] = (15, 4),
    *,
    save_path: str | Path | None = None,
    dpi: int = 160,
) -> tuple[Any, Any]:
    """Plot training and validation loss, ROC AUC, and PR AUC."""

    metrics = [
        ("loss", "val_loss", "Binary Crossentropy Loss", "Loss"),
        ("roc_auc", "val_roc_auc", "ROC AUC", "AUC"),
        ("pr_auc", "val_pr_auc", "PR AUC", "AUC"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, (train_key, val_key, title, ylabel) in zip(axes, metrics):
        # Training metric
        if train_key in history:
            epochs = range(1, len(history[train_key]) + 1)
            ax.plot(
                epochs, history[train_key], label=f"Train {title.replace(' Loss', '')}"
            )

        # Validation metric
        if val_key in history:
            epochs = range(1, len(history[val_key]) + 1)
            ax.plot(epochs, history[val_key], label=f"Val {title.replace(' Loss', '')}")

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()

    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes
