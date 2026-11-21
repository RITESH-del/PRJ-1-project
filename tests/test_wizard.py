"""Tests for interactive guided wizard workflows."""

from __future__ import annotations

import io

from rich.console import Console
from typer.testing import CliRunner

from src.tb_detection_model.cli import app
from src.tb_detection_model.wizard import (
    _dispatch_cli,
    _find_default_image,
    _find_default_model,
    _prompt_build_dataset,
    _prompt_evaluate_model,
    _prompt_predict,
    _prompt_status,
    _prompt_train_model,
    run_wizard,
)

runner = CliRunner()


def test_find_default_image() -> None:
    img = _find_default_image()
    assert isinstance(img, str)
    assert img.endswith(".png")


def test_find_default_model() -> None:
    model_str = _find_default_model()
    assert isinstance(model_str, str)
    assert len(model_str) > 0


def test_dispatch_cli_version_and_unknown() -> None:
    assert _dispatch_cli(["--version"]) == 0
    assert _dispatch_cli(["nonexistent-command"]) == 2


def test_prompt_predict_cancel(monkeypatch) -> None:
    def_img = _find_default_image()
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(f"{def_img}\nmodels/dinov2_518\nauto\nn\n"),
    )
    console = Console(file=io.StringIO())
    args = _prompt_predict(console)
    assert args is None


def test_prompt_predict_confirm(monkeypatch) -> None:
    def_img = _find_default_image()
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(f"{def_img}\nmodels/dinov2_518\nauto\ny\n"),
    )
    console = Console(file=io.StringIO())
    args = _prompt_predict(console)
    assert args is not None
    assert args[0:2] == ["model", "predict"]
    assert "--image" in args
    assert def_img in args


def test_prompt_predict_nonexistent_decline(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO("nonexistent_image_12345.png\nn\n"),
    )
    console = Console(file=io.StringIO())
    args = _prompt_predict(console)
    assert args is None


def test_prompt_build_dataset_cancel(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO("data/raw\ndata/processed\n0.7\n0.15\n0.15\nn\n"),
    )
    console = Console(file=io.StringIO())
    args = _prompt_build_dataset(console)
    assert args is None


def test_prompt_build_dataset_confirm(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO("data/raw\ndata/processed\n0.7\n0.15\n0.15\ny\n"),
    )
    console = Console(file=io.StringIO())
    args = _prompt_build_dataset(console)
    assert args is not None
    assert args[0:2] == ["data", "build"]
    assert "--train-ratio" in args


def test_prompt_train_model_cancel(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(
            "facebook/dinov2-small\nmodels/dinov2_w\n5\n32\n1e-4\nn\nn\n"
        ),
    )
    console = Console(file=io.StringIO())
    args = _prompt_train_model(console)
    assert args is None


def test_prompt_train_model_confirm(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(
            "facebook/dinov2-small\nmodels/dinov2_w\n5\n32\n1e-4\nn\ny\n"
        ),
    )
    console = Console(file=io.StringIO())
    args = _prompt_train_model(console)
    assert args is not None
    assert args[0:2] == ["model", "train"]
    assert "--epochs" in args


def test_prompt_evaluate_model_cancel(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO("models/dinov2_518\ntest\n32\nauto\nn\n"),
    )
    console = Console(file=io.StringIO())
    args = _prompt_evaluate_model(console)
    assert args is None


def test_prompt_evaluate_model_confirm(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO("models/dinov2_518\ntest\n32\nauto\ny\n"),
    )
    console = Console(file=io.StringIO())
    args = _prompt_evaluate_model(console)
    assert args is not None
    assert args[0:2] == ["model", "evaluate"]
    assert "--split" in args


def test_prompt_status_plain(monkeypatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
    console = Console(file=io.StringIO())
    args = _prompt_status(console)
    assert args == ["status"]


def test_prompt_status_json(monkeypatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    console = Console(file=io.StringIO())
    args = _prompt_status(console)
    assert args == ["status", "--json"]


def test_run_wizard_exit_immediate(monkeypatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("6\n"))
    console = Console(file=io.StringIO())
    run_wizard(console)


def test_run_wizard_quit_alias(monkeypatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("q\n"))
    console = Console(file=io.StringIO())
    run_wizard(console)


def test_run_wizard_status_workflow(monkeypatch) -> None:
    # 5 (status) -> n (plain) -> n (do not perform another action)
    monkeypatch.setattr("sys.stdin", io.StringIO("5\nn\nn\n"))
    console = Console(file=io.StringIO())
    run_wizard(console)


def test_wizard_cli_command() -> None:
    result = runner.invoke(app, ["wizard"], input="6\n")
    assert result.exit_code == 0
    assert "Guided Wizard" in result.stdout
    assert "Exiting wizard" in result.stdout


def test_guide_cli_alias() -> None:
    result = runner.invoke(app, ["guide"], input="6\n")
    assert result.exit_code == 0
    assert "Guided Wizard" in result.stdout
    assert "Exiting wizard" in result.stdout
