import os
from pathlib import Path

# src/semseg/paths.py -> project root
ROOT_DIR = Path(__file__).resolve().parents[2]

# Data
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data")).resolve()
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_SPLITS_DIR = DATA_DIR / "splits"

# General
CONFIGS_DIR = ROOT_DIR / "configs"

OUTPUTS_DIR = Path(os.getenv("OUTPUTS_DIR", ROOT_DIR / "outputs")).resolve()
FIGS_DIR = OUTPUTS_DIR / "figures"


def ensure_dirs() -> None:
    for directory in (DATA_RAW_DIR, DATA_SPLITS_DIR, CONFIGS_DIR, FIGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def find_latest_run_path(name: str, outputs_dir: Path = OUTPUTS_DIR) -> Path:
    runs = sorted(outputs_dir.glob(f"*/*_{name}"))
    if not runs:
        raise FileNotFoundError(f"No runs named {name!r} in {outputs_dir}")
    return runs[-1]
