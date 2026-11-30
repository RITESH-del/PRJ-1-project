"""Unified TOML configuration loading, precedence, and resolution saving."""

from __future__ import annotations

import copy
import hashlib
import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from tb_detection.core.data.make_dataset import (
    CONFIG as DEFAULT_DATASET_CONFIG,
    ConfigurationError,
    DatasetConfig,
)
from tb_detection.core.transforms.pipeline import VALID_TRANSFORM_MODES

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "tb-detection.toml"
BASE_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.toml"


class ConfigFileError(ValueError):
    """Raised when a TOML configuration cannot be loaded or mapped."""


@dataclass(frozen=True)
class ModelConfig:
    """All user-tunable model training and evaluation parameters."""

    model_name: str = "facebook/dinov2-small"
    data_dir: Path = DEFAULT_DATASET_CONFIG.processed_dir
    output_dir: Path = PROJECT_ROOT / "models" / "dinov2"
    report_dir: Path = PROJECT_ROOT / "reports"
    results_dir: Path = PROJECT_ROOT / "results"
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 1e-4
    freeze_backbone: bool = False
    backbone_lr: float | None = None
    train_top_k: int = 2
    patience: int = 3
    auto_class_weights: bool = False
    pos_weight: float | None = None
    augment: bool = True
    device: str = "auto"
    seed: int = 42
    num_workers: int = 2
    dual_representation: bool = True
    transform_mode: str = "otsu_nov21"
    mask_mode: str | None = None
    target_size: tuple[int, int] | None = None
    warmup_ratio: float = 0.05
    layer_decay: float = 0.75
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    monitor_metric: str = "val_auc"
    deterministic: bool = False
    hf_model: str | None = None
    pretrained_weights: Path | None = None
    use_tta: bool = False
    tta_scales: tuple[int, ...] = (480, 518, 560)
    tta_hflip: bool = True
    tta_multi_crop: bool = False


STARTER_CONFIG = """# TB Detection Model experiment configuration.
# Relative paths are resolved from this file's directory.

[dataset]
input_dir = "data/raw"
output_dir = "data/processed"
seed = 42
target_size = [518, 518]
manifest_filename = "manifest.csv"
archive_glob = "*.zip"
train_archives = []
validation_archives = []
test_archives = []

[dataset.split_ratios]
train = 0.70
val = 0.15
test = 0.15

[preprocessing]
minimum_image_size = [50, 50]
minimum_image_mean = 5.0
roi_mode = "anatomical"
roi_height_fraction = [0.02, 0.98]
roi_width_fraction = [0.02, 0.98]
median_blur_kernel = 0
bilateral_filter = true
clahe_clip_limit = 1.5
clahe_tile_grid_size = [16, 16]
transform_mode = "otsu_nov21"
mask_mode = "otsu_nov21"

[logging]
level = "INFO"
scan_log_interval = 1000
process_log_interval = 100

[model]
name = "facebook/dinov2-small"
data_dir = "data/processed"
output_dir = "models/dinov2"
report_dir = "reports"
results_dir = "results"
target_size = [518, 518]
transform_mode = "otsu_nov21"
mask_mode = "otsu_nov21"
epochs = 5
batch_size = 32
learning_rate = 0.0001
freeze_backbone = false
train_top_k = 2
patience = 3
warmup_ratio = 0.05
layer_decay = 0.75
monitor_metric = "val_auc"
auto_class_weights = false
device = "auto"
seed = 42
num_workers = 2
dual_representation = true
deterministic = false
"""

_LEVELS = {
    name: getattr(logging, name)
    for name in ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")
}


def _default_mapping() -> dict[str, object]:
    config = DEFAULT_DATASET_CONFIG
    return {
        "dataset": {
            "input_dir": str(config.raw_dir),
            "output_dir": str(config.processed_dir),
            "seed": config.default_seed,
            "target_size": list(config.target_size),
            "manifest_filename": config.manifest_filename,
            "archive_glob": config.archive_glob,
            "train_archives": [],
            "validation_archives": [],
            "test_archives": [],
            "split_ratios": dict(config.split_ratios),
        },
        "preprocessing": {
            "minimum_image_size": list(config.minimum_image_size),
            "minimum_image_mean": config.minimum_image_mean,
            "roi_mode": config.roi_mode,
            "roi_height_fraction": list(config.roi_height_fraction),
            "roi_width_fraction": list(config.roi_width_fraction),
            "median_blur_kernel": config.median_blur_kernel,
            "bilateral_filter": config.bilateral_filter,
            "bilateral_d": config.bilateral_d,
            "bilateral_sigma_color": config.bilateral_sigma_color,
            "bilateral_sigma_space": config.bilateral_sigma_space,
            "clahe_clip_limit": config.clahe_clip_limit,
            "clahe_tile_grid_size": list(config.clahe_tile_grid_size),
            "transform_mode": config.transform_mode,
            "mask_mode": config.mask_mode,
        },
        "logging": {
            "level": logging.getLevelName(config.log_level),
            "scan_log_interval": config.scan_log_interval,
            "process_log_interval": config.process_log_interval,
        },
        "model": {
            "name": "facebook/dinov2-small",
            "data_dir": str(config.processed_dir),
            "output_dir": str((PROJECT_ROOT / "models" / "dinov2").resolve()),
            "report_dir": str((PROJECT_ROOT / "reports").resolve()),
            "results_dir": str((PROJECT_ROOT / "results").resolve()),
            "target_size": None,
            "transform_mode": "otsu_nov21",
            "mask_mode": None,
            "epochs": 5,
            "batch_size": 32,
            "learning_rate": 1e-4,
            "freeze_backbone": False,
            "train_top_k": 2,
            "patience": 3,
            "warmup_ratio": 0.05,
            "layer_decay": 0.75,
            "weight_decay": 0.05,
            "label_smoothing": 0.05,
            "monitor_metric": "val_auc",
            "deterministic": False,
            "auto_class_weights": False,
            "pos_weight": None,
            "backbone_lr": None,
            "augment": True,
            "device": "auto",
            "seed": 42,
            "num_workers": 2,
            "dual_representation": True,
            "hf_model": None,
            "use_tta": False,
            "tta_scales": [480, 518, 560],
            "tta_hflip": True,
            "tta_multi_crop": False,
        },
    }


def _merge(base: dict[str, object], overlay: Mapping[str, object]) -> None:
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)  # type: ignore[arg-type]
        else:
            base[key] = copy.deepcopy(value)


def _resolve_paths(
    table: dict[str, object],
    keys: tuple[str, ...],
    prefix: str,
    base_dir: Path,
) -> None:
    for key in keys:
        value = table.get(key)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ConfigFileError(
                    f"{prefix}.{key} must be a non-empty path"
                )
            table[key] = str((base_dir / value).resolve())


def _read_layer(path: Path) -> dict[str, object]:
    try:
        with path.open("rb") as config_file:
            values = tomllib.load(config_file)
    except FileNotFoundError as exc:
        raise ConfigFileError(f"configuration file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigFileError(f"invalid TOML in {path}: {exc}") from exc

    if not isinstance(values, dict):
        raise ConfigFileError(f"configuration must be a TOML table: {path}")
    values = copy.deepcopy(values)
    dataset = values.get("dataset", {})
    if not isinstance(dataset, dict):
        raise ConfigFileError("[dataset] must be a TOML table")
    _resolve_paths(
        dataset, ("input_dir", "output_dir"), "dataset", path.parent
    )

    model = values.get("model", {})
    if isinstance(model, dict):
        keys = ("data_dir", "output_dir", "report_dir", "results_dir")
        _resolve_paths(model, keys, "model", path.parent)
    return values


def _section(values: Mapping[str, object], name: str) -> Mapping[str, object]:
    section = values.get(name, {})
    if not isinstance(section, Mapping):
        raise ConfigFileError(f"[{name}] must be a TOML table")
    return section


def _two_ints(value: object, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigFileError(f"{name} must contain exactly two integers")
    if any(
        not isinstance(item, int) or isinstance(item, bool) for item in value
    ):
        raise ConfigFileError(f"{name} must contain exactly two integers")
    return int(value[0]), int(value[1])


def _two_numbers(value: object, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigFileError(f"{name} must contain exactly two numbers")
    if any(
        not isinstance(item, (int, float)) or isinstance(item, bool)
        for item in value
    ):
        raise ConfigFileError(f"{name} must contain exactly two numbers")
    return float(value[0]), float(value[1])


def _archives(value: object, name: str) -> tuple[str, ...] | None:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ConfigFileError(
            f"dataset.{name} must be a list of archive names"
        )
    return tuple(value) or None


def _logging_level(value: object) -> int:
    if not isinstance(value, str) or value.upper() not in _LEVELS:
        choices = ", ".join(sorted(_LEVELS))
        raise ConfigFileError(f"logging.level must be one of: {choices}")
    return _LEVELS[value.upper()]


def _apply_overrides(
    values: dict[str, object], overrides: Mapping[str, object]
) -> None:
    dataset = values["dataset"]
    logging_values = values["logging"]
    preprocessing = values["preprocessing"]
    assert isinstance(dataset, dict)
    assert isinstance(logging_values, dict)
    assert isinstance(preprocessing, dict)
    preprocessing_keys = {
        "minimum_image_size",
        "minimum_image_mean",
        "roi_mode",
        "roi_height_fraction",
        "roi_width_fraction",
        "median_blur_kernel",
        "bilateral_filter",
        "bilateral_d",
        "bilateral_sigma_color",
        "bilateral_sigma_space",
        "clahe_clip_limit",
        "clahe_tile_grid_size",
        "transform_mode",
        "mask_mode",
        "scan_log_interval",
        "process_log_interval",
    }
    model = values.get("model")
    for key, value in overrides.items():
        if key.startswith("model.") and isinstance(model, dict):
            model[key.removeprefix("model.")] = value
        elif key == "log_level":
            logging_values["level"] = value
        elif key == "split_ratios":
            if not isinstance(value, Mapping):
                raise ConfigFileError("split_ratios override must be a table")
            ratios = dataset["split_ratios"]
            if not isinstance(ratios, dict):
                raise ConfigFileError(
                    "dataset.split_ratios must be a TOML table"
                )
            ratios.update(value)
        elif key in preprocessing_keys:
            preprocessing[key] = value
        else:
            dataset[key] = value


def _make_config(values: Mapping[str, object]) -> DatasetConfig:
    dataset = _section(values, "dataset")
    ratios = dataset.get("split_ratios")
    if not isinstance(ratios, Mapping):
        raise ConfigFileError("dataset.split_ratios must be a TOML table")
    preprocessing = _section(values, "preprocessing")
    logging_values = _section(values, "logging")
    try:
        return DatasetConfig(
            raw_dir=Path(str(dataset["input_dir"])),
            processed_dir=Path(str(dataset["output_dir"])),
            archive_glob=str(dataset["archive_glob"]),
            manifest_filename=str(dataset["manifest_filename"]),
            split_ratios=(
                ("train", float(ratios["train"])),
                ("val", float(ratios["val"])),
                ("test", float(ratios["test"])),
            ),
            default_seed=int(dataset["seed"]),  # type: ignore
            target_size=_two_ints(
                dataset["target_size"], "dataset.target_size"
            ),
            minimum_image_size=_two_ints(
                preprocessing["minimum_image_size"],
                "preprocessing.minimum_image_size",
            ),
            minimum_image_mean=float(
                preprocessing["minimum_image_mean"]  # type: ignore[arg-type]
            ),
            roi_mode=str(preprocessing.get("roi_mode", "anatomical")),
            roi_height_fraction=_two_numbers(
                preprocessing["roi_height_fraction"],
                "preprocessing.roi_height_fraction",
            ),
            roi_width_fraction=_two_numbers(
                preprocessing["roi_width_fraction"],
                "preprocessing.roi_width_fraction",
            ),
            median_blur_kernel=int(
                preprocessing.get("median_blur_kernel", 0)  # type: ignore
            ),
            bilateral_filter=bool(preprocessing.get("bilateral_filter", True)),
            bilateral_d=int(
                preprocessing.get("bilateral_d", 5)  # type: ignore
            ),
            bilateral_sigma_color=float(
                preprocessing.get(
                    "bilateral_sigma_color", 30.0
                )  # type: ignore
            ),
            bilateral_sigma_space=float(
                preprocessing.get(
                    "bilateral_sigma_space", 30.0
                )  # type: ignore
            ),
            clahe_clip_limit=float(
                preprocessing["clahe_clip_limit"]  # type: ignore
            ),
            clahe_tile_grid_size=_two_ints(
                preprocessing["clahe_tile_grid_size"],
                "preprocessing.clahe_tile_grid_size",
            ),
            transform_mode=str(
                preprocessing.get("transform_mode", "otsu_nov21")
            ),
            mask_mode=str(preprocessing.get("mask_mode", "otsu_nov21")),
            log_level=_logging_level(logging_values["level"]),
            scan_log_interval=int(
                logging_values["scan_log_interval"]  # type: ignore
            ),
            process_log_interval=int(
                logging_values["process_log_interval"]  # type: ignore
            ),
            train_archives=_archives(
                dataset.get("train_archives", []), "train_archives"
            ),
            validation_archives=_archives(
                dataset.get("validation_archives", []),
                "validation_archives",
            ),
            test_archives=_archives(
                dataset.get("test_archives", []), "test_archives"
            ),
        )
    except (ConfigurationError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ConfigurationError):
            raise ConfigFileError(str(exc)) from exc
        raise ConfigFileError(f"invalid dataset configuration: {exc}") from exc


def load_config(
    config_path: Path | None = None,
    *,
    overrides: Mapping[str, object] | None = None,
) -> DatasetConfig:
    """Load defaults, TOML layers, then explicit CLI overrides."""
    values = _default_mapping()
    if DEFAULT_CONFIG_PATH.exists():
        _merge(values, _read_layer(DEFAULT_CONFIG_PATH))
    if config_path is not None:
        _merge(values, _read_layer(config_path))
    if overrides:
        _apply_overrides(values, overrides)
    return _make_config(values)


def _validate_model_config_bounds(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    train_top_k: int,
    patience: int,
    pos_weight: float | None,
    transform_mode: str,
    warmup_ratio: float,
    layer_decay: float,
    monitor_metric: str,
) -> None:
    positive_checks = (
        ("model.epochs", epochs),
        ("model.batch_size", batch_size),
        ("model.learning_rate", learning_rate),
    )
    for name, val in positive_checks:
        if val <= 0:
            raise ConfigFileError(f"{name} must be positive")
    if train_top_k < 0:
        raise ConfigFileError("model.train_top_k must be non-negative")
    if patience < 0:
        raise ConfigFileError("model.patience must be non-negative")
    if pos_weight is not None and pos_weight <= 0:
        raise ConfigFileError("model.pos_weight must be positive")
    _validate_training_options(
        transform_mode, warmup_ratio, layer_decay, monitor_metric
    )


def _validate_training_options(
    transform_mode: str,
    warmup_ratio: float,
    layer_decay: float,
    monitor_metric: str,
) -> None:
    if (
        transform_mode not in VALID_TRANSFORM_MODES
        and transform_mode != "auto"
    ):
        choices = sorted(VALID_TRANSFORM_MODES)
        raise ConfigFileError(f"model.transform_mode must be one of {choices}")
    if not (0.0 <= warmup_ratio < 1.0):
        raise ConfigFileError("model.warmup_ratio must be in [0, 1)")
    if not (0.0 < layer_decay <= 1.0):
        raise ConfigFileError("model.layer_decay must be in (0, 1]")
    if monitor_metric not in {"val_auc", "val_loss"}:
        raise ConfigFileError(
            "model.monitor_metric must be 'val_auc' or 'val_loss'"
        )


def _parse_optional_target_size(value: object) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        if value <= 0:
            raise ConfigFileError("model.target_size must be positive")
        return (int(value), int(value))
    pair = _two_ints(value, "model.target_size")
    if pair[0] <= 0 or pair[1] <= 0:
        raise ConfigFileError("model.target_size must contain positive ints")
    return pair


def _make_model_config(values: Mapping[str, object]) -> ModelConfig:
    model = _section(values, "model")
    default_data_dir = DEFAULT_DATASET_CONFIG.processed_dir
    try:
        data_dir = Path(str(model.get("data_dir", default_data_dir)))
        output_dir = Path(
            str(model.get("output_dir", PROJECT_ROOT / "models" / "dinov2"))
        )
        report_dir = Path(
            str(model.get("report_dir", PROJECT_ROOT / "reports"))
        )
        results_dir = Path(
            str(model.get("results_dir", PROJECT_ROOT / "results"))
        )
        epochs = int(model["epochs"])  # type: ignore
        batch_size = int(model["batch_size"])  # type: ignore
        learning_rate = float(model["learning_rate"])  # type: ignore
        freeze_backbone = bool(model.get("freeze_backbone", False))
        train_top_k = int(model.get("train_top_k", 2))  # type: ignore
        patience = int(model.get("patience", 3))  # type: ignore
        auto_class_weights = bool(model.get("auto_class_weights", False))
        pos_weight_val = model.get("pos_weight")
        pos_weight = (
            float(pos_weight_val)  # type: ignore
            if pos_weight_val is not None
            else None
        )
        device = str(model.get("device", "auto"))
        seed = int(model.get("seed", 42))  # type: ignore
        num_workers = int(model.get("num_workers", 2))  # type: ignore
        model_name = str(
            model.get("name", model.get("model_name", "facebook/dinov2-small"))
        )
        backbone_lr_val = model.get("backbone_lr")
        backbone_lr = (
            float(backbone_lr_val)  # type: ignore
            if backbone_lr_val is not None
            else None
        )
        augment = bool(model.get("augment", True))
        dual_representation = bool(model.get("dual_representation", True))
        mask_mode_raw = model.get("mask_mode")
        mask_mode = str(mask_mode_raw) if mask_mode_raw is not None else None
        default_tm = "otsu_nov21" if dual_representation else "xray_gray_3ch"
        transform_mode = str(
            model.get("transform_mode", mask_mode or default_tm)
        ).lower()
        target_size = _parse_optional_target_size(model.get("target_size"))
        warmup_ratio = float(model.get("warmup_ratio", 0.05))  # type: ignore
        layer_decay = float(model.get("layer_decay", 0.75))  # type: ignore
        weight_decay = float(model.get("weight_decay", 0.05))  # type: ignore
        label_smoothing = float(
            model.get("label_smoothing", 0.05)  # type: ignore
        )
        monitor_metric = str(model.get("monitor_metric", "val_auc"))
        deterministic = bool(model.get("deterministic", False))
        hf_model_val = model.get("hf_model")
        hf_model = str(hf_model_val).strip() if hf_model_val else None
        pw_val = model.get("pretrained_weights")
        pretrained_weights = Path(str(pw_val)) if pw_val is not None else None
        use_tta = bool(model.get("use_tta", False))
        scales_raw = model.get("tta_scales", (480, 518, 560))
        if isinstance(scales_raw, (list, tuple)):
            tta_scales = tuple(int(s) for s in scales_raw)
        else:
            tta_scales = (480, 518, 560)
        tta_hflip = bool(model.get("tta_hflip", True))
        tta_multi_crop = bool(model.get("tta_multi_crop", False))
        _validate_model_config_bounds(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            train_top_k=train_top_k,
            patience=patience,
            pos_weight=pos_weight,
            transform_mode=transform_mode,
            warmup_ratio=warmup_ratio,
            layer_decay=layer_decay,
            monitor_metric=monitor_metric,
        )
        return ModelConfig(
            model_name=model_name,
            data_dir=data_dir,
            output_dir=output_dir,
            report_dir=report_dir,
            results_dir=results_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            freeze_backbone=freeze_backbone,
            train_top_k=train_top_k,
            patience=patience,
            auto_class_weights=auto_class_weights,
            pos_weight=pos_weight,
            backbone_lr=backbone_lr,
            augment=augment,
            device=device,
            seed=seed,
            num_workers=num_workers,
            dual_representation=dual_representation,
            transform_mode=transform_mode,
            mask_mode=mask_mode,
            target_size=target_size,
            warmup_ratio=warmup_ratio,
            layer_decay=layer_decay,
            weight_decay=weight_decay,
            label_smoothing=label_smoothing,
            monitor_metric=monitor_metric,
            deterministic=deterministic,
            hf_model=hf_model,
            pretrained_weights=pretrained_weights,
            use_tta=use_tta,
            tta_scales=tta_scales,
            tta_hflip=tta_hflip,
            tta_multi_crop=tta_multi_crop,
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ConfigFileError):
            raise
        raise ConfigFileError(f"invalid model configuration: {exc}") from exc


def load_model_config(
    config_path: Path | None = None,
    *,
    overrides: Mapping[str, object] | None = None,
) -> ModelConfig:
    """Load defaults, TOML layers, and explicit overrides for model."""
    values = _default_mapping()
    if DEFAULT_CONFIG_PATH.exists():
        _merge(values, _read_layer(DEFAULT_CONFIG_PATH))
    if config_path is not None:
        _merge(values, _read_layer(config_path))
    if overrides:
        _apply_overrides(values, overrides)
    return _make_model_config(values)


def as_model_dict(config: ModelConfig) -> dict[str, object]:
    """Return stable, JSON-serializable model configuration values."""
    return {
        "model": {
            "name": config.model_name,
            "data_dir": str(config.data_dir),
            "output_dir": str(config.output_dir),
            "report_dir": str(config.report_dir),
            "results_dir": str(config.results_dir),
            "target_size": (
                list(config.target_size) if config.target_size else None
            ),
            "transform_mode": config.transform_mode,
            "mask_mode": config.mask_mode,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "backbone_lr": config.backbone_lr,
            "warmup_ratio": config.warmup_ratio,
            "layer_decay": config.layer_decay,
            "weight_decay": config.weight_decay,
            "label_smoothing": config.label_smoothing,
            "monitor_metric": config.monitor_metric,
            "freeze_backbone": config.freeze_backbone,
            "train_top_k": config.train_top_k,
            "patience": config.patience,
            "auto_class_weights": config.auto_class_weights,
            "pos_weight": config.pos_weight,
            "augment": config.augment,
            "dual_representation": config.dual_representation,
            "deterministic": config.deterministic,
            "device": config.device,
            "seed": config.seed,
            "num_workers": config.num_workers,
            "hf_model": config.hf_model,
            "use_tta": config.use_tta,
            "tta_scales": list(config.tta_scales),
            "tta_hflip": config.tta_hflip,
            "tta_multi_crop": config.tta_multi_crop,
        }
    }


def as_dict(config: DatasetConfig) -> dict[str, object]:
    """Return stable, JSON-serializable effective configuration values."""
    return {
        "dataset": {
            "input_dir": str(config.raw_dir),
            "output_dir": str(config.processed_dir),
            "seed": config.default_seed,
            "target_size": list(config.target_size),
            "manifest_filename": config.manifest_filename,
            "archive_glob": config.archive_glob,
            "train_archives": list(config.train_archives or ()),
            "validation_archives": list(config.validation_archives or ()),
            "test_archives": list(config.test_archives or ()),
            "split_ratios": dict(config.split_ratios),
        },
        "preprocessing": {
            "minimum_image_size": list(config.minimum_image_size),
            "minimum_image_mean": config.minimum_image_mean,
            "roi_mode": config.roi_mode,
            "roi_height_fraction": list(config.roi_height_fraction),
            "roi_width_fraction": list(config.roi_width_fraction),
            "median_blur_kernel": config.median_blur_kernel,
            "bilateral_filter": config.bilateral_filter,
            "bilateral_d": config.bilateral_d,
            "bilateral_sigma_color": config.bilateral_sigma_color,
            "bilateral_sigma_space": config.bilateral_sigma_space,
            "clahe_clip_limit": config.clahe_clip_limit,
            "clahe_tile_grid_size": list(config.clahe_tile_grid_size),
            "transform_mode": config.transform_mode,
            "mask_mode": config.mask_mode,
        },
        "logging": {
            "level": logging.getLevelName(config.log_level),
            "scan_log_interval": config.scan_log_interval,
            "process_log_interval": config.process_log_interval,
        },
    }


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, (list, tuple)):
        inner = ", ".join(_format_toml_value(v) for v in val)
        return f"[{inner}]"
    if isinstance(val, Path):
        return f'"{val.as_posix()}"'
    return f'"{str(val)}"'


def write_resolved_toml(
    config_mapping: Mapping[str, Mapping[str, Any]],
    output_path: Path,
) -> str:
    """Serialize resolved configuration to TOML and return its SHA-256."""
    lines: list[str] = [
        "# Auto-generated resolved configuration for reproducibility.",
        "",
    ]
    for section, items in config_mapping.items():
        lines.append(f"[{section}]")
        for key, value in sorted(items.items()):
            if value is None:
                continue
            if isinstance(value, Mapping):
                continue
            lines.append(f"{key} = {_format_toml_value(value)}")
        lines.append("")
    content = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_starter_config(path: Path, *, force: bool = False) -> None:
    """Write the documented starter TOML, refusing accidental overwrite."""
    if path.exists() and not force:
        raise ConfigFileError(
            f"configuration already exists: {path} (use --force to replace)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STARTER_CONFIG, encoding="utf-8")
