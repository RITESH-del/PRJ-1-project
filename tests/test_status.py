"""Tests for system and project status diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from src.tb_detection_model.cli import app
from src.tb_detection_model.status import (
    ConfigStatus,
    DataStatus,
    EnvironmentStatus,
    ModelsStatus,
    ReportsStatus,
    SystemStatus,
    _count_manifest_rows,
    _count_split_images,
    _inspect_config,
    _inspect_environment,
    _inspect_models,
    _inspect_raw_data,
    _inspect_reports,
    format_status_dict,
    format_status_rich,
    get_system_status,
)

runner = CliRunner()


def test_inspect_environment() -> None:
    env = _inspect_environment()
    assert isinstance(env, EnvironmentStatus)
    assert env.python_version
    assert env.os_name
    assert env.torch_version


def test_inspect_config_valid(tmp_path: Path) -> None:
    cfg_file = tmp_path / "valid.toml"
    cfg_file.write_text(
        """[dataset]
input_dir = "raw"
output_dir = "processed"
seed = 42
target_size = [224, 224]
[dataset.split_ratios]
train = 0.7
val = 0.15
test = 0.15
[logging]
level = "INFO"
"""
    )
    status = _inspect_config(cfg_file)
    assert isinstance(status, ConfigStatus)
    assert status.exists is True
    assert status.valid is True
    assert status.error is None


def test_inspect_config_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.toml"
    status = _inspect_config(missing)
    assert status.exists is False
    assert status.valid is False
    assert "not found" in str(status.error)


def test_inspect_config_invalid(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("invalid = [toml\n")
    status = _inspect_config(bad_cfg)
    assert status.exists is True
    assert status.valid is False
    assert status.error is not None


def test_inspect_raw_data(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "sample1.zip").write_bytes(b"PK001" * 100)
    (raw_dir / "sample2.zip").write_bytes(b"PK002" * 200)
    (raw_dir / "ignored.txt").write_text("ignore me")

    archives, total_mb = _inspect_raw_data(raw_dir)
    assert len(archives) == 2
    assert archives[0].name == "sample1.zip"
    assert archives[1].name == "sample2.zip"
    assert total_mb >= 0.0


def test_count_split_images(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    (train_dir / "TB").mkdir(parents=True)
    (train_dir / "Normal").mkdir(parents=True)
    (train_dir / "TB" / "tb1.png").write_bytes(b"png")
    (train_dir / "TB" / "tb2.png").write_bytes(b"png")
    (train_dir / "Normal" / "norm1.png").write_bytes(b"png")

    info = _count_split_images(train_dir, "train")
    assert info.split == "train"
    assert info.tb_count == 2
    assert info.normal_count == 1
    assert info.total_count == 3


def test_count_manifest_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "manifest.csv"
    assert _count_manifest_rows(csv_path) == 0
    csv_path.write_text("header1,header2\nrow1,val1\nrow2,val2\n")
    assert _count_manifest_rows(csv_path) == 2


def test_inspect_models(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    m1 = models_dir / "model_a"
    m1.mkdir(parents=True)
    (m1 / "best_model.pt").write_bytes(b"ckpt" * 50)
    (m1 / "model.safetensors").write_bytes(b"safe" * 50)

    status = _inspect_models(models_dir)
    assert isinstance(status, ModelsStatus)
    assert status.total_models == 1
    assert status.total_checkpoints == 2
    assert status.models[0].name == "model_a"


def test_inspect_reports(tmp_path: Path) -> None:
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    (rep_dir / "eval.md").write_text("# Report")
    (rep_dir / "metrics.json").write_text("{}")
    sub = rep_dir / "figures"
    sub.mkdir()
    (sub / "plot1.png").write_bytes(b"png")

    status = _inspect_reports(rep_dir)
    assert isinstance(status, ReportsStatus)
    assert "eval.md" in status.report_files
    assert "metrics.json" in status.metrics_files
    assert status.figure_count == 1


def test_get_system_status() -> None:
    status = get_system_status()
    assert isinstance(status, SystemStatus)
    assert isinstance(status.environment, EnvironmentStatus)
    assert isinstance(status.config, ConfigStatus)
    assert isinstance(status.data, DataStatus)
    assert isinstance(status.models, ModelsStatus)
    assert isinstance(status.reports, ReportsStatus)


def test_format_status_dict() -> None:
    status = get_system_status()
    d = format_status_dict(status)
    assert "environment" in d
    assert "config" in d
    assert "data" in d
    assert "models" in d
    assert "reports" in d
    assert d["environment"]["python_version"]
    assert isinstance(d["data"]["splits"], dict)


def test_format_status_rich() -> None:
    status = get_system_status()
    # Ensure rendering succeeds without throwing exceptions
    format_status_rich(status)


def test_status_cli_plain() -> None:
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "System Diagnostics" in result.stdout
    assert "Environment & Hardware" in result.stdout


def test_status_cli_json() -> None:
    result = runner.invoke(app, ["status", "--json"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout)
    assert "environment" in parsed
    assert "data" in parsed
    assert "models" in parsed


def test_doctor_cli_alias() -> None:
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout)
    assert "environment" in parsed
