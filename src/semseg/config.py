from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf


class Config:
    def __str__(self) -> str:
        lines = [f"{self.__class__.__name__}({self.name}):"]
        for f in fields(self):
            value = getattr(self, f.name)
            lines.append(f"  {f.name:<16}: {value!r}")
        return "\n".join(lines)


# Dataset Config


@dataclass
class SplitConfig:
    random_state: int = MISSING
    val_fraction: float = MISSING
    test_fraction: float = MISSING


@dataclass
class DatasetConfig(Config):
    name: str = MISSING
    filename: str = MISSING
    ignore_index: int | None = None
    split: SplitConfig = field(default_factory=SplitConfig)


# Split Config


@dataclass
class SplitScriptConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)


# Experiment Config


@dataclass
class SamplingConfig:
    samples_per_image: int = 100


@dataclass
class FeatureConfig:
    name: str = MISSING
    params: dict[str, Any] = field(default_factory=dict)
    with_position: bool = False


@dataclass
class TaskConfig:
    type: str = MISSING
    target_classes: list[str] = MISSING
    class_names: list[str] | None = None


@dataclass
class ModelConfig:
    name: str = MISSING
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputConfig:
    save_checkpoint: bool = True


@dataclass
class RunConfig(Config):
    name: str = MISSING
    random_state: int = MISSING
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

@dataclass
class InferenceConfig:
    run: str = MISSING
    source: str = MISSING
    threshold: float | None = None
    resize: list[int] | None = None
# Functions


def register_configs() -> None:
    """Register structured dataclass schemas with Hydra's ConfigStore."""
    ConfigStore.instance().store(name="experiment_schema", node=RunConfig)
    ConfigStore.instance().store(name="split_schema", node=SplitScriptConfig)
    ConfigStore.instance().store(name="inference_schema", node=InferenceConfig)


def load_run_config(run_dir: Path) -> RunConfig:
    schema = OmegaConf.structured(RunConfig)
    saved = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    return OmegaConf.to_object(OmegaConf.merge(schema, saved))


def load_dataset_config(cfg_path: Path) -> DatasetConfig:
    schema = OmegaConf.structured(DatasetConfig)
    saved = OmegaConf.load(cfg_path)
    return OmegaConf.to_object(OmegaConf.merge(schema, saved))