import logging
from pathlib import Path

import cv2
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf

from semseg.config import InferenceConfig, register_configs
from semseg.features import make_featurizer
from semseg.inference import (
    load_run,
    predict_frame,
    proba_to_gray,
    read_rgb,
    side_by_side,
)
from semseg.io import save_json
from semseg.paths import CONFIGS_DIR

logger = logging.getLogger(__name__)
register_configs()

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def collect_sources(source: Path) -> list[Path]:
    supported = IMAGE_EXT | VIDEO_EXT
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in supported)
    if source.suffix.lower() in supported:
        return [source]
    raise ValueError(f"Unsupported source: {source}")

def infer_image(path: Path, predict, out_dir: Path) -> None:
    image = read_rgb(path)
    proba = predict(image)
    cv2.imwrite(str(out_dir / f"{path.stem}_proba.png"), proba_to_gray(proba))
    compare = cv2.cvtColor(side_by_side(image, proba), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_dir / f"{path.stem}_compare.png"), compare)

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def infer_video(path: Path, predict, out_dir: Path) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(out_dir / f"{path.stem}_compare.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (2 * width, height),  # due frame affiancati
    )

    try:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            proba = predict(rgb)
            writer.write(cv2.cvtColor(side_by_side(rgb, proba), cv2.COLOR_RGB2BGR))
            i += 1
            logger.info(f"Frame {i}/{total}")
    finally:
        cap.release()
        writer.release()

def infer(cfg: InferenceConfig, out_dir: Path) -> Path:
    run_cfg, model, ckpt_threshold = load_run(to_absolute_path(cfg.run))
    threshold = cfg.threshold if cfg.threshold is not None else ckpt_threshold
    featurize = make_featurizer(run_cfg.features)
    logger.info(f"Run: {run_cfg.name} | features: {run_cfg.features.name}")

    def predict(image):
        proba, _ = predict_frame(model, image, featurize, threshold, cfg.resize)
        return proba

    source = Path(to_absolute_path(cfg.source))
    paths = collect_sources(source)
    logger.info(f"Found {len(paths)} file(s) in {source}")

    for path in paths:
        if path.suffix.lower() in VIDEO_EXT:
            infer_video(path, predict, out_dir)
        else:
            infer_image(path, predict, out_dir)
        logger.info(f"Saved {path.stem}")

    save_json(
        {"run": run_cfg.name, "source": source, "threshold": threshold, "resize": cfg.resize},
        out_dir / "inference.json",
    )
    logger.info(f"Results saved to {out_dir.resolve()}")
    return out_dir


@hydra.main(config_path=str(CONFIGS_DIR), config_name="inference")
def main(cfg) -> None:
    infer(
        cfg=OmegaConf.to_object(cfg),
        out_dir=Path(HydraConfig.get().runtime.output_dir),
    )


if __name__ == "__main__":
    main()