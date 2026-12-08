import numpy as np


def hflip(image, labels):
    """Mirror an image and its label mask left to right."""
    return (
        np.ascontiguousarray(image[:, ::-1]),
        np.ascontiguousarray(labels[:, ::-1]),
    )
