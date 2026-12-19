"""One strict configuration tree; relative paths are relative to project_root."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from pact_gbm.exceptions import DataError


@dataclass
class DataConfig:
    scoring: str = "mean_expression"
    root: str = "datasets"
    derived: str = "datasets/derived"
    labels: str | None = None
    clinical: str | None = None
    expression: str | None = None
    hallmark: str | None = None
    annotation: str | None = None
    uuid_mapping: str | None = None
    external_manifest: str | None = None
    label_source: str = ""
    label_version: str = "WHO2021"
    labels_confirmed: bool = False
    expression_kind: str = "log_normalized_expression"
    expression_confirmed: bool = False
    min_genes: int = 5
    min_coverage: float = 0.2
    max_archive_bytes: int = 100_000_000_000
    max_compression_ratio: float = 1000.0
    min_age: int = 18
    sequence_aliases: dict[str, list[str]] = field(
        default_factory=lambda: {
            "t1": ["t1"],
            "t1ce": ["t1gd", "t1ce", "t1c", "t1-gd", "t1post"],
            "t2": ["t2"],
            "flair": ["flair", "t2flair"],
        }
    )


@dataclass
class PreprocessingConfig:
    version: int = 2
    slices: int = 16
    size: int = 224
    margin_mm: float = 5.0
    lower_percentile: float = 0.5
    upper_percentile: float = 99.5
    slice_lower: float = 5.0
    slice_upper: float = 95.0
    support_min_fraction: float = 0.01
    support_max_fraction: float = 0.8
    skull_stripped: bool = True
    coregistered: bool = True
    registration: bool = False
    storage_dtype: str = "float32"


@dataclass
class ModelConfig:
    weights: str = "~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    weights_sha256: str = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    weights_source: str = "torchvision ResNet18 IMAGENET1K_V1"
    standardize_features: bool = False
    feature_set: str = "final"

    dimension: int = 12
    pathways: int = 50
    experts: int = 2
    dropout: float = 0.2
    extraction_chunk: int = 32
    cache_dtype: str = "float16"
    memory_cap_gib: float = 10.0
    device: str = "auto"

    @property
    def feature_width(self) -> int:
        return {
            "final": 512,
            "multiscale": 896,
            "multiscale_contrast": 928,
            "spatial": 1025,
            "spatial_focus": 1025,
        }[self.feature_set]


@dataclass
class TrainingConfig:
    batch_size: int = 16
    num_workers: int = 0
    lr: float = 0.0003
    weight_decay: float = 0.001
    max_epochs: int = 120
    fixed_epochs: bool = False
    regularized: bool = False
    balance_branches: bool = False
    image_only_epochs: int = 0
    patience: int = 15
    warmup: int = 5
    grad_clip: float = 1.0
    lambda_pair: float = 0.1
    lambda_unpaired: float = 0.05
    auxiliary_ramp: int = 10
    temperature_calibration: bool = False
    kd_temperature: float = 2.0
    kd_weight: float = 0.5
    mask_probability: float = 0.2
    teacher_epochs: int = 30


@dataclass
class ExperimentConfig:
    folds: int = 5
    split_seeds: list[int] = field(default_factory=lambda: [17, 31, 47, 61, 89])
    budget: int = 20
    compare_mri_features: bool = False
    spatial_features: bool = False
    selection_seed: int = 17
    shuffle_seed: int = 17
    split_seed: int = 17
    seeds: list[int] = field(default_factory=lambda: [17, 29, 43])
    validation_fraction: float = 0.2
    inner_folds: int = 3
    ridge_alpha: float = 10.0
    transport_mass: float = 0.75
    max_edges: int = 1_000_000
    min_shared_pathways: int = 1
    anchor_fraction: float = 1.0
    bootstrap_resamples: int = 2000
    permutations: int = 5000
    label_smoothing: float = 0.1
    thresholds: float = 0.5


@dataclass
class Config:
    project_root: str = "."
    output: str = "outputs"
    synthetic: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiments: ExperimentConfig = field(default_factory=ExperimentConfig)

    def path(self, value: str) -> Path:
        p = Path(value).expanduser()
        return p.resolve() if p.is_absolute() else (Path(self.project_root) / p).resolve()

    @property
    def derived(self) -> Path:
        return self.path(self.data.derived)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.experiments.spatial_features:
            if not self.training.balance_branches or self.model.feature_set not in {
                "multiscale_contrast",
                "spatial",
                "spatial_focus",
            }:
                raise DataError("Spatial comparison requires balanced training and a spatial candidate")
        elif self.model.feature_set not in {"final", "multiscale", "multiscale_contrast"}:
            raise DataError("Invalid MRI feature set")
        if type(self.training.balance_branches) is not bool or (
            self.training.balance_branches
            and (
                not self.training.regularized
                or self.training.mask_probability != 0
                or self.experiments.anchor_fraction != 1
            )
        ):
            raise DataError(
                "Balanced branches require regularized training with all measured pairs available"
            )
        if type(self.training.regularized) is not bool or (
            self.training.regularized
            and (
                not self.experiments.compare_mri_features
                or self.training.image_only_epochs != 10
                or self.training.max_epochs != 200
                or self.data.external_manifest
            )
        ):
            raise DataError("Regularized training requires the internal multiscale 10 + 190 epoch schedule")
        if self.experiments.compare_mri_features:
            if (
                self.experiments.budget != 3
                or not self.training.fixed_epochs
                or not self.model.standardize_features
            ):
                raise DataError("MRI comparison requires three candidates, fixed epochs and fit-only scaling")
        elif self.model.feature_set != "final":
            raise DataError("Extended descriptors require the internal MRI comparison profile")
        if (
            type(self.training.image_only_epochs) is not int
            or not 0 <= self.training.image_only_epochs < self.training.max_epochs
        ):
            raise DataError("image_only_epochs must be an integer below max_epochs")
        if self.data.scoring != "mean_expression" or self.preprocessing.version != 2:
            raise DataError("Unsupported processing protocol")
        if type(self.experiments.budget) is not int or any(
            type(n) is not int or n < 1
            for n in [self.experiments.bootstrap_resamples, self.experiments.permutations]
        ):
            raise DataError("Invalid repetitions or search budget")
        if not 0 <= self.training.mask_probability <= 1 or self.experiments.budget < 1:
            raise DataError("Invalid masking probability or budget")
        if (
            len(set(self.experiments.split_seeds)) != len(self.experiments.split_seeds)
            or not self.experiments.split_seeds
            or any(type(s) is not int or s < 0 for s in self.experiments.split_seeds)
        ):
            raise DataError("Invalid split seeds")
        aliases = self.data.sequence_aliases
        if set(aliases) != {"t1", "t1ce", "t2", "flair"} or any(
            not isinstance(v, list) or not v for v in aliases.values()
        ):
            raise DataError("sequence_aliases must define nonempty alias lists for t1,t1ce,t2,flair")
        names = [name.lower() for group in aliases.values() for name in group if isinstance(name, str)]
        if len(names) != sum(len(group) for group in aliases.values()) or len(names) != len(set(names)):
            raise DataError("Sequence aliases must be unique case-insensitive strings")
        if (self.model.dimension, self.model.pathways, self.model.experts) != (12, 50, 2):
            raise DataError("Research architecture requires D=12, M=50, E=2")
        if self.preprocessing.slices != 16 or self.preprocessing.size != 224:
            raise DataError("Prepared image contract requires 16 slices of 224x224")
        if self.data.expression_kind not in {
            "raw_counts",
            "normalized_expression",
            "log_normalized_expression",
        }:
            raise DataError("Unknown expression_kind")
        if self.model.device not in {"auto", "cpu", "cuda"}:
            raise DataError("device must be auto, cpu, or cuda")
        for obj, names in [
            (self.training, ["batch_size", "max_epochs", "patience", "teacher_epochs"]),
            (self.model, ["extraction_chunk"]),
            (self.experiments, ["folds", "inner_folds", "max_edges"]),
            (self.data, ["min_genes", "max_archive_bytes"]),
        ]:
            for name in names:
                value = getattr(obj, name)
                if type(value) is not int or value <= 0:
                    raise DataError(f"{name} must be a positive integer")
        for value in [
            self.data.min_coverage,
            self.experiments.transport_mass,
            self.experiments.anchor_fraction,
            self.model.dropout,
        ]:
            if not 0 <= value <= 1:
                raise DataError("Coverage, mass, fraction and dropout must be in [0,1]")
        if not 0 < self.experiments.validation_fraction < 1:
            raise DataError("validation_fraction must be in (0,1)")
        if self.training.num_workers < 0 or self.training.lr <= 0 or self.experiments.ridge_alpha <= 0:
            raise DataError("Invalid workers, learning rate, or Ridge penalty")
        if self.experiments.folds < 2 or self.experiments.inner_folds < 2:
            raise DataError("Cross-validation requires at least two folds")
        if (
            not self.experiments.seeds
            or any(type(s) is not int or s < 0 for s in self.experiments.seeds)
            or len(set(self.experiments.seeds)) != len(self.experiments.seeds)
        ):
            raise DataError("seeds must be a nonempty list of unique nonnegative integers")
        if not (
            0 <= self.preprocessing.lower_percentile < self.preprocessing.upper_percentile <= 100
            and 0 <= self.preprocessing.slice_lower < self.preprocessing.slice_upper <= 100
        ):
            raise DataError("Invalid intensity/slice percentile interval")
        if not 0 < self.preprocessing.support_min_fraction < self.preprocessing.support_max_fraction <= 1:
            raise DataError("Invalid brain support QC limits")
        if (
            self.model.memory_cap_gib <= 0
            or self.training.lambda_pair < 0
            or self.training.lambda_unpaired < 0
        ):
            raise DataError("Memory cap must be positive and auxiliary coefficients nonnegative")
        if self.training.warmup < 0 or self.training.auxiliary_ramp < 0 or self.training.weight_decay < 0:
            raise DataError("Warmup, auxiliary ramp and weight decay must be nonnegative")
        if self.preprocessing.storage_dtype not in {"float16", "float32"} or self.model.cache_dtype not in {
            "float16",
            "float32",
        }:
            raise DataError("Storage dtype must be float16 or float32")
        if self.synthetic and "outputs/smoke" not in str(self.path(self.output)):
            raise DataError("Synthetic outputs must be confined to outputs/smoke")


def _merge(base: dict, updates: dict) -> dict:
    out = dict(base)
    for key, val in updates.items():
        out[key] = _merge(out.get(key, {}), val) if isinstance(val, dict) else val
    return out


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()

    def read(p: Path, seen: set[Path]) -> dict:
        if p in seen:
            raise DataError(f"Configuration include cycle: {p}")
        if not p.is_file():
            raise DataError(f"Configuration not found: {p}")
        obj = yaml.safe_load(p.read_text()) or {}
        if not isinstance(obj, dict):
            raise DataError("Configuration must be a YAML mapping")
        include = obj.pop("include", None)
        return _merge(read((p.parent / include).resolve(), seen | {p}), obj) if include else obj

    raw = read(path, set())
    allowed = {f.name for f in fields(Config)}
    if set(raw) - allowed:
        raise DataError(f"Unknown configuration keys: {sorted(set(raw) - allowed)}")
    constructors = {
        "data": DataConfig,
        "preprocessing": PreprocessingConfig,
        "model": ModelConfig,
        "training": TrainingConfig,
        "experiments": ExperimentConfig,
    }
    for key, cls in constructors.items():
        values = raw.get(key, {})
        if not isinstance(values, dict) or set(values) - {f.name for f in fields(cls)}:
            raise DataError(f"Invalid or unknown configuration keys in {key}: {values}")
        defaults = cls()
        for name, value in values.items():
            default = getattr(defaults, name)
            if isinstance(default, str) and not isinstance(value, str):
                raise DataError(f"{key}.{name} must be a string")
            if isinstance(default, list) and not isinstance(value, list):
                raise DataError(f"{key}.{name} must be a list")
            if isinstance(default, dict) and not isinstance(value, dict):
                raise DataError(f"{key}.{name} must be a mapping")
            if default is not None and (isinstance(default, bool) and type(value) is not bool):
                raise DataError(f"{key}.{name} must be boolean")
            if (
                isinstance(default, (int, float))
                and not isinstance(default, bool)
                and (isinstance(value, bool) or not isinstance(value, (int, float)))
            ):
                raise DataError(f"{key}.{name} must be numeric")
        raw[key] = cls(**values)
    root = Path(raw.get("project_root", ".."))
    raw["project_root"] = str((path.parent / root).resolve() if not root.is_absolute() else root)
    config = Config(**raw)
    config.validate()
    return config
