import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from functools import partial

from semseg.config import FeatureConfig


def _patches(image: NDArray, rows: NDArray, cols: NDArray, size: int) -> NDArray:
    """Return normalized patches shaped (N, size, size, 3)."""
    if size < 1 or size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer.")
    r = size // 2
    padded = np.pad(image, ((r, r), (r, r), (0, 0)), mode="edge")
    windows = sliding_window_view(padded, (size, size), axis=(0, 1))
    # Indexing copies only the requested windows: (N, 3, size, size)
    return windows[rows, cols].transpose(0, 2, 3, 1).astype(np.float32) / 255.0


def rgb(image, rows, cols):
    return image[rows, cols].astype(np.float32) / 255.0


def patch(image, rows, cols, patch_size: int):
    x = _patches(image, rows, cols, patch_size)
    return x.reshape(len(x), -1)


def patch_tensor(image, rows, cols, patch_size: int):
    return _patches(image, rows, cols, patch_size)


def stats(image, rows, cols, patch_size: int):
    if patch_size < 3:
        raise ValueError("stats requires patch_size >= 3.")
    x = _patches(image, rows, cols, patch_size)
    gray = x.mean(axis=-1)
    dy, dx = np.gradient(gray, axis=(1, 2))
    gradient = np.hypot(dx, dy).mean(axis=(1, 2))
    return np.column_stack((x.mean(axis=(1, 2)), x.var(axis=(1, 2)), gradient)).astype(
        np.float32
    )

def full_image(image, rows=None, cols=None):
    if rows is not None or cols is not None:
        raise ValueError("image feature operates on full images, not sampled pixels.")
    return image.astype(np.float32) / 255.0

FEATURES = {
    "rgb": rgb,
    "patch": patch,
    "patch_tensor": patch_tensor,
    "patch_stats": stats,
    "image": full_image,
}

def _validate_rgb_image(image: NDArray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Expected a uint8 RGB image (H, W, 3).")

def extract_features(
    image: NDArray,
    rows: NDArray | None = None,
    cols: NDArray | None = None,
    *,
    name: str,
    params: dict | None = None,
    with_position: bool = False,
) -> NDArray[np.float32]:
    _validate_rgb_image(image)
    if name not in FEATURES:
        raise ValueError(f"Unknown feature {name!r}. Available: {sorted(FEATURES)}")
    if name != "image" and (rows is None or cols is None):
        raise ValueError(f"Feature {name!r} requires pixel coordinates (rows, cols).")

    x = FEATURES[name](image, rows, cols, **(params or {}))

    if with_position:
        if x.ndim != 2:
            raise ValueError("with_position requires flat features.")
        height, width = image.shape[:2]
        position = np.column_stack(
            (cols / max(width - 1, 1), rows / max(height - 1, 1))
        )
        x = np.column_stack((x, position)).astype(np.float32)

    return x


def make_featurizer(cfg: FeatureConfig):
    return partial(
        extract_features,
        name=cfg.name,
        params=cfg.params,
        with_position=cfg.with_position,
    )
