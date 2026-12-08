from dataclasses import dataclass, field
from pathlib import Path
import joblib
import json

from semseg.paths import find_latest_run_path
from semseg.config import load_run_config
from semseg.data import load_splits
from semseg.features import make_featurizer

from typing import Any


def save_checkpoint(checkpoint: Any, path: str | Path) -> Path:
    """Save a sklearn/joblib without overwriting a file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()

    if suffix in {".joblib", ".pkl", ".pickle"}:
        with destination.open("xb") as file:
            joblib.dump({"model": checkpoint}, file)
        return destination

    raise ValueError(f"Unsupported checkpoint extension '{suffix}'. Use .joblib, .pkl")


def load_checkpoint(path: str | Path) -> Any:
    """Load a checkpoint."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    suffix = source.suffix.lower()
    if suffix in {".joblib", ".pkl", ".pickle"}:
        payload = joblib.load(source)
        if isinstance(payload, dict) and "model" in payload:
            return payload["model"]
        return payload

    raise ValueError(f"Unsupported checkpoint extension '{suffix}'. Use .joblib, .pkl")


def _json_default(value: Any):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def save_json(data: Any, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=_json_default)
    return destination


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


# Run loading


@dataclass
class Run:
    model_key: str
    feature_key: str
    dir: Path
    cfg: Any
    model: Any
    threshold: float
    featurize: Any
    val_metrics: dict
    test_idx: list
    test_metrics: dict = field(default_factory=dict)
    test_data: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.model_key}_{self.feature_key}"


def load_run(model_key: str, feature_key: str, size: int | None = None) -> Run:
    run_name = (
        f"{model_key}_{feature_key}_{str(size)}"
        if size is not None
        else f"{model_key}_{feature_key}"
    )
    run_dir = find_latest_run_path(run_name)
    cfg = load_run_config(run_dir)
    checkpoint = load_checkpoint(run_dir / "checkpoints" / "model.joblib")
    _, _, test_idx = load_splits(run_dir / "results" / "splits.json")
    return Run(
        model_key,
        feature_key,
        run_dir,
        cfg,
        checkpoint["model"],
        checkpoint["threshold"],
        make_featurizer(cfg.features),
        load_json(run_dir / "results" / "validation_metrics.json"),
        list(test_idx),
    )
