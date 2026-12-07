from pathlib import Path

import numpy as np

from semseg.config import load_run_config
from semseg.io import load_checkpoint
from semseg.paths import find_latest_run_path

import cv2


def load_run(run: str | Path):
    """Return (RunConfig, model, threshold) from a run folder or a run name."""
    run_dir = Path(run)
    if not run_dir.is_dir():
        run_dir = find_latest_run_path(str(run))
    cfg = load_run_config(run_dir)
    checkpoint = load_checkpoint(run_dir / "checkpoints" / "model.joblib")
    return cfg, checkpoint["model"], checkpoint["threshold"]

def predict_probability_map(model, image, featurize, batch_size: int = 4096):
    """Predict a pixel-wise probability map for an image in batches."""
    height, width = image.shape[:2]
    result = np.empty(height * width, dtype=np.float32)

    for start in range(0, result.size, batch_size):
        flat = np.arange(start, min(start + batch_size, result.size))
        rows, cols = np.unravel_index(flat, (height, width))
        result[flat] = model.predict_proba(featurize(image, rows, cols))[:, 1]

    return result.reshape(height, width)

def predict_frame(model, image, featurize, threshold, resize=None, batch_size=16384):
    """image: RGB uint8 (H, W, 3). Return (proba, mask) at the original resolution."""
    height, width = image.shape[:2]
    if resize:
        x = cv2.resize(image, tuple(resize), interpolation=cv2.INTER_AREA)
    else:
        x = image
    proba = predict_probability_map(model, x, featurize, batch_size)
    if resize:
        proba = cv2.resize(proba, (width, height), interpolation=cv2.INTER_LINEAR)
    return proba, (proba >= threshold).astype(np.uint8)

def read_rgb(path: Path) -> np.ndarray:
    """Load an image as RGB uint8 (H, W, 3)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def proba_to_gray(proba: np.ndarray) -> np.ndarray:
    """Probability map [0, 1] -> grayscale uint8 (white = floor)."""
    return (np.clip(proba, 0, 1) * 255).astype(np.uint8)


def side_by_side(image: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Original on the left, probability map on the right. RGB (H, 2W, 3)."""
    gray = cv2.cvtColor(proba_to_gray(proba), cv2.COLOR_GRAY2RGB)
    return np.hstack([image, gray])