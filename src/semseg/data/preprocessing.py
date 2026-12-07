import numpy as np

from numpy.typing import ArrayLike, NDArray


def binarize_mask(labels: ArrayLike, target_class_ids: ArrayLike) -> NDArray[np.uint8]:
    """Convert target class identifiers in a label mask to binary labels"""
    return np.isin(labels, target_class_ids).astype(np.uint8)


def segmentation_targets(
    labels: ArrayLike,
    target_class_ids: ArrayLike,
    ignore_index: int | None = 0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Dense targets and valid-pixel weights for one mask, each shaped (H, W, 1)"""
    labels = np.asarray(labels)
    y = binarize_mask(labels, target_class_ids).astype(np.float32)
    if ignore_index is None:
        w = np.ones(labels.shape, dtype=np.float32)
    else:
        w = (labels != ignore_index).astype(np.float32)
    return y[..., None], w[..., None]
