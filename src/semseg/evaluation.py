from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_f1_threshold(y_true: ArrayLike, y_proba: ArrayLike) -> float:
    if not np.any(np.asarray(y_true) == 1):
        raise ValueError("Threshold tuning requires positive samples.")

    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(
        2 * precision * recall, total, out=np.zeros_like(total), where=total > 0
    )
    return float(thresholds[np.argmax(f1)])


def evaluate_binary_segmentation(
    y_true: ArrayLike, y_pred: ArrayLike, y_proba: ArrayLike
) -> dict[str, Any]:
    return {
        "auc": float(roc_auc_score(y_true, y_proba)),
        "ap": float(average_precision_score(y_true, y_proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "iou": float(jaccard_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def print_metrics(metrics: dict[str, Any]) -> None:
    for name in ("auc", "ap", "accuracy", "precision", "recall", "f1", "iou"):
        if name in metrics:
            print(f"{name.upper():<12} {metrics[name]:.3f}")
    if "confusion_matrix" in metrics:
        print("Confusion matrix (rows: true, cols: predicted):")
        print(np.array(metrics["confusion_matrix"]))
