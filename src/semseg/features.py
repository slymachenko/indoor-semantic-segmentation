from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from semseg.config import FeatureConfig

PIXEL = "pixel"
IMAGE = "image"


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


def full_image(image):
    return image.astype(np.float32) / 255.0


@dataclass(frozen=True)
class FeatureSpec:
    fn: Callable
    kind: str  # PIXEL or IMAGE
    flat: bool = True  # output is (N, D); required by with_position


FEATURES = {
    "rgb": FeatureSpec(rgb, PIXEL),
    "patch": FeatureSpec(patch, PIXEL),
    "patch_tensor": FeatureSpec(patch_tensor, PIXEL, flat=False),
    "patch_stats": FeatureSpec(stats, PIXEL),
    "image": FeatureSpec(full_image, IMAGE, flat=False),
}


def _spec(name: str) -> FeatureSpec:
    if name not in FEATURES:
        raise ValueError(f"Unknown feature {name!r}. Available: {sorted(FEATURES)}")
    return FEATURES[name]


def feature_kind(name: str) -> str:
    """Return PIXEL or IMAGE for a registered feature."""
    return _spec(name).kind


def validate_feature(name: str, with_position: bool = False) -> FeatureSpec:
    """Check a feature setting before any data is loaded."""
    spec = _spec(name)
    if with_position and not spec.flat:
        raise ValueError(
            f"with_position requires flat (N, D) features, but {name!r} is not flat."
        )
    return spec


def _validate_rgb_image(image: NDArray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Expected a uint8 RGB image (H, W, 3).")


def extract_features(
    image: NDArray,
    rows: NDArray,
    cols: NDArray,
    *,
    name: str,
    params: dict | None = None,
    with_position: bool = False,
) -> NDArray[np.float32]:
    """Extract features for the sampled pixels (rows, cols) of an image."""
    spec = validate_feature(name, with_position)
    if spec.kind != PIXEL:
        raise ValueError(f"{name!r} is an image feature; use extract_image_features.")
    _validate_rgb_image(image)

    x = spec.fn(image, rows, cols, **(params or {}))

    if with_position:
        height, width = image.shape[:2]
        position = np.column_stack(
            (cols / max(width - 1, 1), rows / max(height - 1, 1))
        )
        x = np.column_stack((x, position)).astype(np.float32)

    return x


def extract_image_features(
    image: NDArray, *, name: str, params: dict | None = None
) -> NDArray[np.float32]:
    """Extract a dense (H, W, C) feature tensor from a complete image"""
    spec = validate_feature(name)
    if spec.kind != IMAGE:
        raise ValueError(f"{name!r} is a pixel feature; use extract_features.")
    _validate_rgb_image(image)
    return spec.fn(image, **(params or {}))


def make_featurizer(cfg: "FeatureConfig"):
    """Return `featurize(image, rows, cols)` for pixel features, `featurize(image)` for image features"""
    spec = validate_feature(cfg.name, cfg.with_position)
    if spec.kind == IMAGE:
        return partial(extract_image_features, name=cfg.name, params=cfg.params)
    return partial(
        extract_features,
        name=cfg.name,
        params=cfg.params,
        with_position=cfg.with_position,
    )
