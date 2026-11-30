"""Compatibility shim re-exporting unified config from ``tb_detection``."""

from __future__ import annotations

from tb_detection.core.config import (
    BASE_CONFIG_PATH,
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    STARTER_CONFIG,
    ConfigFileError,
    ModelConfig,
    as_dict,
    as_model_dict,
    load_config,
    load_model_config,
    write_resolved_toml,
    write_starter_config,
)

__all__ = [
    "BASE_CONFIG_PATH",
    "ConfigFileError",
    "DEFAULT_CONFIG_PATH",
    "ModelConfig",
    "PROJECT_ROOT",
    "STARTER_CONFIG",
    "as_dict",
    "as_model_dict",
    "load_config",
    "load_model_config",
    "write_resolved_toml",
    "write_starter_config",
]
