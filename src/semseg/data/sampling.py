from collections.abc import Callable, Sequence

import numpy as np

from semseg.data.augmentation import hflip as hflip_pair
from semseg.data.preprocessing import binarize_mask


def sample_pixels(labels, n: int, rng, ignore_index: int | None = 0):
    valid = np.ones(labels.shape, dtype=bool)
    if ignore_index is not None:
        valid = labels != ignore_index
    candidates = np.flatnonzero(valid)
    chosen = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    return np.unravel_index(chosen, labels.shape)


def build_samples(
    dataset,
    indices: Sequence[int],
    target_class_ids: Sequence[int],
    featurize: Callable,
    *,
    samples_per_image: int,
    seed: int,
    ignore_index: int | None = 0,
    hflip: bool = False,
):
    if samples_per_image < 1:
        raise ValueError("samples_per_image must be positive.")

    rng = np.random.default_rng(seed)
    x_parts, y_parts = [], []

    for index in indices:
        image, labels = dataset.get_pair(int(index))
        if image.shape[:2] != labels.shape:
            raise ValueError("labels must match image height and width.")

        views = [(image, labels)]
        if hflip:  # mirrored copy, sampled independently of the original
            views.append(hflip_pair(image, labels))

        for view_image, view_labels in views:
            rows, cols = sample_pixels(
                view_labels, samples_per_image, rng, ignore_index
            )
            if len(rows) == 0:
                continue

            x_parts.append(featurize(view_image, rows, cols))
            y_parts.append(binarize_mask(view_labels[rows, cols], target_class_ids))

    if not x_parts:
        raise ValueError("No valid labeled pixels found.")

    return np.concatenate(x_parts), np.concatenate(y_parts)
