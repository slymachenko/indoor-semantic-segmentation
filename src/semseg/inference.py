import numpy as np

from semseg.data.preprocessing import binarize_mask
from semseg.data.sampling import sample_pixels
from semseg.features import IMAGE
from semseg.models import input_kind


def predict_probability_map(model, image, featurize, batch_size: int = 4096):
    """Predict a pixel-wise probability map for an image"""
    if input_kind(model) == IMAGE:
        return model.predict_proba(featurize(image)[None])[0].astype(np.float32)

    height, width = image.shape[:2]
    result = np.empty(height * width, dtype=np.float32)

    for start in range(0, result.size, batch_size):
        flat = np.arange(start, min(start + batch_size, result.size))
        rows, cols = np.unravel_index(flat, (height, width))
        result[flat] = model.predict_proba(featurize(image, rows, cols))[:, 1]

    return result.reshape(height, width)


def predict_sampled_pixels(
    model,
    dataset,
    indices,
    target_class_ids,
    featurize,
    *,
    samples_per_image: int,
    seed: int,
    ignore_index: int | None = 0,
):
    """Predict full-image probabilities and evaluate on sampled valid pixels"""
    rng = np.random.default_rng(seed)
    batch_size = getattr(model, "batch_size", 1)
    ys, probas = [], []

    for start in range(0, len(indices), batch_size):
        xs, coords = [], []
        for index in indices[start : start + batch_size]:
            image, labels = dataset.get_pair(int(index))
            rows, cols = sample_pixels(labels, samples_per_image, rng, ignore_index)
            if len(rows) == 0:
                continue
            xs.append(featurize(image))
            ys.append(binarize_mask(labels[rows, cols], target_class_ids))
            coords.append((rows, cols))

        if not xs:
            continue
        proba_maps = model.predict_proba(np.stack(xs))
        for proba_map, (rows, cols) in zip(proba_maps, coords):
            probas.append(proba_map[rows, cols])

    if not ys:
        raise ValueError("No valid labeled pixels found.")

    return np.concatenate(ys), np.concatenate(probas)
