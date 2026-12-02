import hydra
from omegaconf import OmegaConf
import logging
from pathlib import Path

from semseg.data.dataset import NYUDepthV2Dataset
from semseg.data import create_splits, get_splits_filename, save_splits
from semseg.config import DatasetConfig, register_configs
from semseg.paths import (
    CONFIGS_DIR,
    DATA_RAW_DIR,
    DATA_SPLITS_DIR,
    ensure_dirs,
)

logger = logging.getLogger(__name__)
register_configs()


def split(
    cfg: DatasetConfig,
    dataset_dir: Path = DATA_RAW_DIR,
    output_dir: Path = DATA_SPLITS_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = NYUDepthV2Dataset(dataset_dir / cfg.filename)
    try:
        train_indices, val_indices, test_indices = create_splits(
            scene_names=dataset.scene_names,
            validation_fraction=cfg.split.val_fraction,
            test_fraction=cfg.split.test_fraction,
            random_state=cfg.split.random_state,
        )
    finally:
        dataset.close()

    filename = get_splits_filename(
        filename=cfg.filename,
        val_fraction=cfg.split.val_fraction,
        test_fraction=cfg.split.test_fraction,
        random_state=cfg.split.random_state,
    )

    save_splits(
        output_dir / filename,
        train_indices,
        val_indices,
        test_indices,
        random_state=cfg.split.random_state,
    )

    for split_name, indices in [
        ("train", train_indices),
        ("val", val_indices),
        ("test", test_indices),
    ]:
        logger.info(f"Saved {len(indices)} {split_name} indices")


@hydra.main(config_path=str(CONFIGS_DIR), config_name="split")
def main(cfg) -> None:
    ensure_dirs()
    split(OmegaConf.to_object(cfg).dataset)


if __name__ == "__main__":
    main()
