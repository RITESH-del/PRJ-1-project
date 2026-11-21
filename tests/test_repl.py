"""Tests for interactive REPL shell and command dispatcher."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

from prompt_toolkit.completion import NestedCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import to_formatted_text
from rich.console import Console
from typer.testing import CliRunner

from src.tb_detection_model.cli import app
from src.tb_detection_model.repl import (
    _bottom_toolbar,
    _create_history,
    _dispatch_to_app,
    build_nested_completer,
    execute_repl_command,
    expand_command,
    get_command_aliases,
    start_repl,
)

runner = CliRunner()


def test_command_aliases_inventory() -> None:
    aliases = get_command_aliases()
    assert aliases["build"] == ["data", "build"]
    assert aliases["train"] == ["model", "train"]
    assert aliases["predict"] == ["model", "predict"]
    assert aliases["eval"] == ["model", "evaluate"]
    assert aliases["list"] == ["model", "list"]
    assert aliases["info"] == ["model", "info"]
    assert aliases["benchmark"] == ["model", "benchmark"]
    assert aliases["bench"] == ["model", "benchmark"]
    assert aliases["show"] == ["config", "show"]
    assert aliases["doctor"] == ["status"]


def test_expand_command_empty_and_whitespace() -> None:
    assert expand_command("") == []
    assert expand_command("   ") == []
    assert expand_command("  \n  ") == []


def test_expand_command_aliases() -> None:
    assert expand_command("build --seed 42") == [
        "data",
        "build",
        "--seed",
        "42",
    ]
    assert expand_command("train --epochs 5") == [
        "model",
        "train",
        "--epochs",
        "5",
    ]
    assert expand_command("predict --image img.png") == [
        "model",
        "predict",
        "--image",
        "img.png",
    ]
    assert expand_command("eval --split test") == [
        "model",
        "evaluate",
        "--split",
        "test",
    ]
    assert expand_command("list --json") == ["model", "list", "--json"]
    assert expand_command("info dinov2_518") == [
        "model",
        "info",
        "dinov2_518",
    ]
    assert expand_command("benchmark") == ["model", "benchmark"]
    assert expand_command("bench --json") == [
        "model",
        "benchmark",
        "--json",
    ]
    assert expand_command("show --json") == ["config", "show", "--json"]
    assert expand_command("doctor --json") == ["status", "--json"]


def test_expand_command_quoted_paths() -> None:
    tokens = expand_command('predict --image "data/raw images/test.png"')
    assert tokens == [
        "model",
        "predict",
        "--image",
        "data/raw images/test.png",
    ]


def test_expand_command_unrecognized() -> None:
    assert expand_command("data build") == ["data", "build"]
    assert expand_command("unknown command arg") == [
        "unknown",
        "command",
        "arg",
    ]


def test_build_nested_completer() -> None:
    completer = build_nested_completer()
    assert isinstance(completer, NestedCompleter)

    doc = Document("data ")
    completions = [c.text for c in completer.get_completions(doc, None)]
    assert "build" in completions

    doc = Document("model ")
    completions = [c.text for c in completer.get_completions(doc, None)]
    assert "train" in completions
    assert "predict" in completions

    doc = Document("build ")
    completions = [c.text for c in completer.get_completions(doc, None)]
    assert "--config" in completions
    assert "--input-dir" in completions


def test_execute_repl_command_exit() -> None:
    c = Console(file=io.StringIO())
    assert execute_repl_command("exit", c) is False
    assert execute_repl_command("quit", c) is False
    assert execute_repl_command("q", c) is False


def test_execute_repl_command_builtins() -> None:
    c = Console(file=io.StringIO())
    hist: list[str] = []
    assert execute_repl_command("help", c, history_list=hist) is True
    assert execute_repl_command("clear", c, history_list=hist) is True
    assert execute_repl_command("cls", c, history_list=hist) is True
    assert execute_repl_command("history", c, history_list=hist) is True
    assert "help" in hist


def test_execute_repl_command_comments_and_blank() -> None:
    c = Console(file=io.StringIO())
    assert execute_repl_command("", c) is True
    assert execute_repl_command("# comment", c) is True


def test_dispatch_to_app_safe() -> None:
    # Exit codes 0 and 2 should not raise SystemExit
    assert _dispatch_to_app(["--version"]) == 0
    assert _dispatch_to_app(["unknown-cmd"]) == 2


def test_create_history(tmp_path: Path) -> None:
    hist_file = tmp_path / "subdir" / "history.txt"
    hist = _create_history(hist_file)
    assert hist is not None


def test_start_repl_piped_stream() -> None:
    buf = io.StringIO("help\nhistory\nexit\n")
    out = Console(file=io.StringIO())
    start_repl(input_stream=buf, console=out)


def test_repl_cli_command() -> None:
    result = runner.invoke(app, ["repl"], input="help\nexit\n")
    assert result.exit_code == 0
    assert "Interactive Shell Commands" in result.stdout


def test_shell_cli_alias() -> None:
    result = runner.invoke(app, ["shell"], input="exit\n")
    assert result.exit_code == 0
    assert "Exiting interactive shell" in result.stdout


def test_interactive_cli_alias() -> None:
    result = runner.invoke(app, ["interactive"], input="exit\n")
    assert result.exit_code == 0
    assert "Exiting interactive shell" in result.stdout


def test_bottom_toolbar_valid_formatted_text() -> None:
    res = to_formatted_text(_bottom_toolbar())
    assert res is not None
    assert any("[Tab]" in text for _, text in res)
    assert any("help" in text for _, text in res)
    assert any("exit" in text for _, text in res)


def test_start_repl_interactive_mock_session(tmp_path: Path) -> None:
    buf = io.StringIO()
    out = Console(file=buf, color_system=None)
    mock_session = MagicMock()
    mock_session.prompt.side_effect = ["help", "exit"]

    with patch(
        "src.tb_detection_model.repl.PromptSession",
        return_value=mock_session,
    ):
        start_repl(
            history_file=tmp_path / "hist.txt",
            interactive=True,
            console=out,
        )

    output = buf.getvalue()
    assert "Interactive Shell Commands" in output
    assert "Exiting interactive shell" in output
    assert "^C" not in output
    assert mock_session.prompt.call_count == 2


def test_start_repl_interactive_keyboard_interrupt(
    tmp_path: Path,
) -> None:
    buf = io.StringIO()
    out = Console(file=buf, color_system=None)
    mock_session = MagicMock()
    mock_session.prompt.side_effect = [KeyboardInterrupt(), "exit"]

    with patch(
        "src.tb_detection_model.repl.PromptSession",
        return_value=mock_session,
    ):
        start_repl(
            history_file=tmp_path / "hist.txt",
            interactive=True,
            console=out,
        )

    output = buf.getvalue()
    assert "^C" in output
    assert "Exiting interactive shell" in output
    assert mock_session.prompt.call_count == 2
