import numpy as np
from functools import partial
from pathlib import Path
import logging
import hydra
from hydra.core.hydra_config import HydraConfig

from omegaconf import OmegaConf

from semseg.data import get_splits_filename, load_splits
from semseg.data.dataset import NYUDepthV2Dataset
from semseg.data.sampling import build_samples
from semseg.features import IMAGE, make_featurizer
from semseg.inference import predict_sampled_pixels
from semseg.models import build_model, check_compatible, input_kind
from semseg.evaluation import evaluate_binary_segmentation, find_best_f1_threshold
from semseg.io import save_checkpoint, save_json
from semseg.config import (
    RunConfig,
    register_configs,
)
from semseg.paths import (
    CONFIGS_DIR,
    DATA_RAW_DIR,
    DATA_SPLITS_DIR,
    OUTPUTS_DIR,
    ensure_dirs,
)

logger = logging.getLogger(__name__)
register_configs()


def fit_pixel_model(model, dataset, train_idx, val_idx, featurize, target_ids, cfg):
    """Fit on sampled pixels; return validation labels and probabilities."""
    sample = partial(
        build_samples,
        dataset,
        target_class_ids=target_ids,
        featurize=featurize,
        samples_per_image=cfg.sampling.samples_per_image,
        ignore_index=cfg.dataset.ignore_index,
    )
    X_train, y_train = sample(
        train_idx, seed=cfg.random_state, hflip=cfg.augmentation.hflip
    )
    X_val, y_val = sample(val_idx, seed=cfg.random_state + 1)

    fit_kwargs = (
        {"validation_data": (X_val, y_val)}
        if getattr(model, "uses_validation", False)
        else {}
    )
    model.fit(X_train, y_train, **fit_kwargs)
    return y_val, model.predict_proba(X_val)[:, 1]


def fit_image_model(model, dataset, train_idx, val_idx, featurize, target_ids, cfg):
    """Fit on complete images; return validation labels and probabilities of sampled pixels."""
    from semseg.data.batches import SegmentationBatches

    batches = partial(
        SegmentationBatches,
        dataset,
        target_class_ids=target_ids,
        featurize=featurize,
        batch_size=model.batch_size,
        ignore_index=cfg.dataset.ignore_index,
    )
    model.fit(
        batches(
            train_idx,
            shuffle=True,
            seed=cfg.random_state,
            hflip=cfg.augmentation.hflip,
        ),
        validation_data=batches(val_idx),
    )
    return predict_sampled_pixels(
        model,
        dataset,
        val_idx,
        target_ids,
        featurize,
        samples_per_image=cfg.sampling.samples_per_image,
        seed=cfg.random_state + 1,
        ignore_index=cfg.dataset.ignore_index,
    )


def train(cfg: RunConfig, run_dir: Path = OUTPUTS_DIR) -> Path:
    logger.info(f"Running experiment: {cfg.name}")

    # Fail fast, before any data is loaded.
    featurize = make_featurizer(cfg.features)
    model = build_model(cfg.model.name, cfg.model.params, seed=cfg.random_state)
    check_compatible(model, cfg.features.name)

    splits_name = get_splits_filename(
        filename=cfg.dataset.filename,
        val_fraction=cfg.dataset.split.val_fraction,
        test_fraction=cfg.dataset.split.test_fraction,
        random_state=cfg.dataset.split.random_state,
    )
    train_idx, val_idx, test_idx = load_splits(DATA_SPLITS_DIR / splits_name)

    fit = fit_image_model if input_kind(model) == IMAGE else fit_pixel_model

    dataset = NYUDepthV2Dataset(DATA_RAW_DIR / cfg.dataset.filename)
    try:
        target_ids = [dataset.get_class_id(n) for n in cfg.task.target_classes]
        y_val, y_proba = fit(
            model, dataset, train_idx, val_idx, featurize, target_ids, cfg
        )
    finally:
        dataset.close()
    threshold = find_best_f1_threshold(y_val, y_proba)
    y_pred = (y_proba >= threshold).astype(np.uint8)
    metrics = evaluate_binary_segmentation(y_val, y_pred, y_proba)
    metrics["threshold"] = threshold

    if cfg.output.save_checkpoint:
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        save_checkpoint(
            {"model": model, "threshold": threshold}, checkpoint_dir / "model.joblib"
        )

    results_dir = run_dir / "results"
    results_dir.mkdir(exist_ok=True)

    save_json(metrics, results_dir / "validation_metrics.json")
    save_json(
        {"train": train_idx, "validation": val_idx, "test": test_idx},
        results_dir / "splits.json",
    )
    if hasattr(model, "history_"):
        save_json(model.history_, results_dir / "history.json")
    logger.info("Threshold: %.4f | Metrics: %s", threshold, metrics)
    logger.info(f"Results saved to {run_dir.resolve()}")


@hydra.main(config_path=str(CONFIGS_DIR), config_name="config")
def main(cfg) -> None:
    ensure_dirs()
    train(
        cfg=OmegaConf.to_object(cfg), run_dir=Path(HydraConfig.get().runtime.output_dir)
    )


if __name__ == "__main__":
    main()
