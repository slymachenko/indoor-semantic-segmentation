import numpy as np


def predict_probability_map(model, image, featurize, batch_size: int = 4096):
    """Predict a pixel-wise probability map for an image in batches."""
    height, width = image.shape[:2]
    result = np.empty(height * width, dtype=np.float32)

    for start in range(0, result.size, batch_size):
        flat = np.arange(start, min(start + batch_size, result.size))
        rows, cols = np.unravel_index(flat, (height, width))
        result[flat] = model.predict_proba(featurize(image, rows, cols))[:, 1]

    return result.reshape(height, width)
