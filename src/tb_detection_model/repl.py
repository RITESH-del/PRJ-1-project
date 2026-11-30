"""Interactive REPL shell with autocomplete, history, and shortcuts."""

from __future__ import annotations

import logging
from pathlib import Path
import shlex
import sys
from typing import Any, Iterable

import click
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import (
    CompleteEvent,
    Completer,
    Completion,
    NestedCompleter,
    PathCompleter,
)
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from .wizard import run_wizard

LOGGER = logging.getLogger(__name__)

DEFAULT_HISTORY_FILE = Path.home() / ".tb_detection_history"


def get_command_aliases() -> dict[str, list[str]]:
    """Return dictionary of REPL command shortcuts to canonical commands."""
    return {
        "build": ["data", "build"],
        "build-hospitals": ["data", "build-hospitals"],
        "hospitals": ["data", "build-hospitals"],
        "train": ["model", "train"],
        "predict": ["model", "predict"],
        "eval": ["model", "evaluate"],
        "list": ["model", "list"],
        "info": ["model", "info"],
        "benchmark": ["model", "benchmark"],
        "bench": ["model", "benchmark"],
        "show": ["config", "show"],
        "doctor": ["status"],
    }


def expand_command(line: str) -> list[str]:
    """Parse and expand command line tokens using aliases."""
    try:
        tokens = shlex.split(line)
    except ValueError as exc:
        LOGGER.debug("Shell parse error on line '%s': %s", line, exc)
        return []

    if not tokens:
        return []

    aliases = get_command_aliases()
    head = tokens[0]
    if head in aliases:
        return aliases[head] + tokens[1:]
    return tokens


def _build_data_completer(path_c: PathCompleter) -> dict[str, Any]:
    """Construct completion structure for data commands."""
    build_flags: dict[str, Any] = {
        "--config": path_c,
        "--input-dir": path_c,
        "--output-dir": path_c,
        "--seed": None,
        "--target-size": None,
        "--train-ratio": None,
        "--val-ratio": None,
        "--test-ratio": None,
        "--train-archive": None,
        "--validation-archive": None,
        "--test-archive": None,
        "--manifest-filename": None,
        "--archive-glob": None,
        "--log-level": None,
        "--clean-output": None,
        "--no-clean-output": None,
        "--help": None,
    }
    build_hospitals_flags: dict[str, Any] = {
        "--config": path_c,
        "--input-dir": path_c,
        "--output-root": path_c,
        "--output-dir": path_c,
        "--seed": None,
        "--hospital": None,
        "--target-size": None,
        "--train-ratio": None,
        "--val-ratio": None,
        "--test-ratio": None,
        "--roi-mode": None,
        "--log-level": None,
        "--help": None,
    }
    return {
        "build": build_flags,
        "build-hospitals": build_hospitals_flags,
        "extract": {
            "--input-dir": path_c,
            "--output-dir": path_c,
            "--help": None,
        },
        "interim": {
            "--input-dir": path_c,
            "--output-dir": path_c,
            "--sample-size": None,
            "--help": None,
        },
        "validate": {"--help": None},
    }


def _build_model_completer(path_c: PathCompleter) -> dict[str, Any]:
    """Construct completion structure for model commands."""
    train_flags: dict[str, Any] = {
        "--config": path_c,
        "--model-name": None,
        "--data-dir": path_c,
        "--output-dir": path_c,
        "--report-dir": path_c,
        "--epochs": None,
        "--batch-size": None,
        "--lr": None,
        "--freeze-backbone": None,
        "--backbone-lr": None,
        "--train-top-k": None,
        "--patience": None,
        "--auto-class-weights": None,
        "--pos-weight": None,
        "--augment": None,
        "--device": None,
        "--seed": None,
        "--num-workers": None,
        "--dual-representation": None,
        "--eval-split": None,
        "--k8s-gpu": None,
        "--pretrained-weights": path_c,
        "--init-weights": path_c,
        "--help": None,
    }
    eval_flags: dict[str, Any] = {
        "--model-path": path_c,
        "--hf-model": None,
        "--data-dir": path_c,
        "--split": None,
        "--batch-size": None,
        "--device": None,
        "--output-dir": path_c,
        "--report-dir": path_c,
        "--save-report": None,
        "--dual-representation": None,
        "--config": path_c,
        "--tta": None,
        "--no-tta": None,
        "--tta-scales": None,
        "--tta-hflip": None,
        "--no-tta-hflip": None,
        "--tta-multi-crop": None,
        "--no-tta-multi-crop": None,
        "--json": None,
        "--plain": None,
        "--help": None,
    }
    predict_flags: dict[str, Any] = {
        "--image": path_c,
        "--model-path": path_c,
        "--hf-model": None,
        "--hf-token": None,
        "--revision": None,
        "--config": path_c,
        "--device": None,
        "--dual-representation": None,
        "--tta": None,
        "--no-tta": None,
        "--tta-scales": None,
        "--tta-hflip": None,
        "--no-tta-hflip": None,
        "--tta-multi-crop": None,
        "--no-tta-multi-crop": None,
        "--json": None,
        "--plain": None,
        "--help": None,
    }
    return {
        "train": train_flags,
        "evaluate": eval_flags,
        "predict": predict_flags,
        "pull": {"--output-dir": path_c, "--token": None, "--help": None},
        "list": {
            "--models-dir": path_c,
            "--reports-dir": path_c,
            "--split": None,
            "--json": None,
            "--help": None,
        },
        "info": {
            "--models-dir": path_c,
            "--reports-dir": path_c,
            "--split": None,
            "--hf": None,
            "--json": None,
            "--help": None,
        },
        "benchmark": {
            "--reports-dir": path_c,
            "--json": None,
            "--help": None,
        },
    }


def _build_config_completer(path_c: PathCompleter) -> dict[str, Any]:
    """Construct completion structure for configuration commands."""
    return {
        "init": {"--path": path_c, "--force": None, "--help": None},
        "show": {"--config": path_c, "--json": None, "--help": None},
        "validate": {"--config": path_c, "--help": None},
    }


def build_nested_completer() -> NestedCompleter:
    """Build full prompt_toolkit NestedCompleter for CLI and aliases."""
    path_c = PathCompleter()
    data_dict = _build_data_completer(path_c)
    model_dict = _build_model_completer(path_c)
    config_dict = _build_config_completer(path_c)

    status_dict: dict[str, Any] = {"--json": None, "--help": None}

    tree: dict[str, Any] = {
        "data": data_dict,
        "model": model_dict,
        "config": config_dict,
        "status": status_dict,
        "doctor": status_dict,
        "wizard": {"--help": None},
        "guide": {"--help": None},
        "repl": {"--history-file": path_c, "--help": None},
        "shell": {"--history-file": path_c, "--help": None},
        "interactive": {"--history-file": path_c, "--help": None},
        # Direct command aliases
        "build": data_dict["build"],
        "train": model_dict["train"],
        "predict": model_dict["predict"],
        "eval": model_dict["evaluate"],
        "list": model_dict["list"],
        "info": model_dict["info"],
        "benchmark": model_dict["benchmark"],
        "bench": model_dict["benchmark"],
        "show": config_dict["show"],
        # Built-in REPL commands
        "help": None,
        "history": None,
        "clear": None,
        "cls": None,
        "exit": None,
        "quit": None,
        "q": None,
    }
    return NestedCompleter.from_nested_dict(tree)


PATH_FLAGS: set[str] = {
    "--config",
    "--input-dir",
    "--output-dir",
    "--data-dir",
    "--report-dir",
    "--reports-dir",
    "--model-path",
    "--models-dir",
    "--image",
    "--pretrained-weights",
    "--init-weights",
    "--history-file",
    "--path",
}

CHOICE_FLAGS: dict[str, list[str]] = {
    "--device": ["auto", "cuda", "cpu"],
    "--split": ["test", "val", "train"],
    "--eval-split": ["test", "val"],
    "--roi-mode": ["anatomical", "fractional"],
    "--log-level": ["INFO", "DEBUG", "WARNING", "ERROR", "CRITICAL"],
}

SUBCOMMANDS: dict[str, list[str]] = {
    "data": ["build", "extract", "interim", "validate", "--help"],
    "model": [
        "train", "predict", "evaluate", "pull", "list", "info",
        "benchmark", "--help",
    ],
    "config": ["init", "show", "validate", "--help"],
}

COMMAND_FLAGS: dict[str, list[str]] = {
    "train": [
        "--config", "--data-dir", "--output-dir", "--report-dir",
        "--model-name", "--epochs", "--batch-size", "--lr",
        "--freeze-backbone", "--fine-tune", "--backbone-lr",
        "--train-top-k", "--patience", "--auto-class-weights",
        "--no-auto-class-weights", "--pos-weight", "--eval-split",
        "--augment", "--no-augment", "--device", "--seed",
        "--num-workers", "--dual-representation",
        "--no-dual-representation", "--k8s-gpu", "--no-k8s-gpu",
        "--evaluate-test", "--no-evaluate-test",
        "--pretrained-weights", "--init-weights", "--help",
    ],
    "evaluate": [
        "--model-path", "--hf-model", "--data-dir", "--split",
        "--batch-size", "--device", "--output-dir", "--report-dir",
        "--save-report", "--dual-representation",
        "--no-dual-representation", "--config", "--tta", "--no-tta",
        "--tta-scales", "--tta-hflip", "--no-tta-hflip",
        "--tta-multi-crop", "--no-tta-multi-crop", "--json", "--plain",
        "--help",
    ],
    "predict": [
        "--image", "--model-path", "--hf-model", "--hf-token",
        "--revision", "--config", "--device", "--dual-representation",
        "--no-dual-representation", "--tta", "--no-tta",
        "--tta-scales", "--tta-hflip", "--no-tta-hflip",
        "--tta-multi-crop", "--no-tta-multi-crop", "--json", "--plain",
        "--help",
    ],
    "build": [
        "--config", "--input-dir", "--output-dir", "--seed",
        "--target-size", "--train-ratio", "--val-ratio", "--test-ratio",
        "--train-archive", "--validation-archive", "--test-archive",
        "--manifest-filename", "--archive-glob", "--log-level",
        "--clean-output", "--no-clean-output", "--roi-mode", "--help",
    ],
    "extract": ["--input-dir", "--output-dir", "--help"],
    "interim": ["--input-dir", "--output-dir", "--sample-size", "--help"],
    "validate": ["--help"],
    "pull": ["--output-dir", "--token", "--help"],
    "list": [
        "--models-dir", "--reports-dir", "--split", "--json", "--help"
    ],
    "info": [
        "--models-dir", "--reports-dir", "--split", "--hf", "--json",
        "--help",
    ],
    "benchmark": ["--reports-dir", "--json", "--help"],
    "show": ["--config", "--json", "--help"],
    "init": ["--path", "--force", "--help"],
    "status": ["--json", "--help"],
    "repl": ["--history-file", "--help"],
}

TOP_COMMANDS: list[str] = [
    "build", "train", "predict", "eval", "list", "info", "benchmark",
    "bench", "show", "status", "doctor", "wizard", "guide", "data",
    "model", "config", "help", "history", "clear", "cls", "exit",
    "quit", "q",
]


class CliCompleter(Completer):
    """Dynamic multi-option completer that supports unbounded chaining."""

    def __init__(self) -> None:
        self.path_completer = PathCompleter()

    def _split_input(self, text: str) -> tuple[list[str], str]:
        """Split typed text into completed tokens and active prefix."""
        if text.endswith(" "):
            return text.split(), ""
        parts = text.split()
        if not parts:
            return [], ""
        return parts[:-1], parts[-1]

    def _resolve_cmd(self, tokens: list[str]) -> tuple[str | None, int]:
        """Identify canonical command and index where flags begin."""
        if not tokens:
            return None, 0
        t0 = tokens[0]
        if t0 in SUBCOMMANDS:
            if len(tokens) > 1 and not tokens[1].startswith("-"):
                sub = tokens[1]
                if t0 == "model" and sub in ("eval", "evaluate"):
                    return "evaluate", 2
                if t0 == "model" and sub in ("bench", "benchmark"):
                    return "benchmark", 2
                return sub, 2
            return None, 1

        alias_map = {
            "build": "build",
            "train": "train",
            "predict": "predict",
            "eval": "evaluate",
            "evaluate": "evaluate",
            "list": "list",
            "info": "info",
            "benchmark": "benchmark",
            "bench": "benchmark",
            "show": "show",
            "doctor": "status",
            "status": "status",
            "wizard": "wizard",
            "guide": "wizard",
            "pull": "pull",
        }
        return alias_map.get(t0, t0), 1

    def _complete_flags(
        self,
        cmd: str,
        completed_tokens: list[str],
        flag_start: int,
        current_token: str,
    ) -> Iterable[Completion]:
        """Yield unused options for command matching current token."""
        flags = COMMAND_FLAGS.get(cmd, [])
        used = set(completed_tokens[flag_start:])
        repeatable = {
            "--train-archive",
            "--validation-archive",
            "--test-archive",
        }
        for f in flags:
            if (f not in used or f in repeatable) and f.startswith(
                current_token
            ):
                yield Completion(f, start_position=-len(current_token))

    def _complete_top(self, curr: str) -> Iterable[Completion]:
        for cmd in TOP_COMMANDS:
            if cmd.startswith(curr):
                yield Completion(cmd, start_position=-len(curr))

    def _complete_subcommands(
        self, t0: str, curr: str
    ) -> Iterable[Completion]:
        for sub in SUBCOMMANDS[t0]:
            if sub.startswith(curr):
                yield Completion(sub, start_position=-len(curr))

    def _complete_param_value(
        self, prev: str, curr: str, complete_event: CompleteEvent
    ) -> Iterable[Completion] | None:
        if prev in PATH_FLAGS:
            sub_doc = Document(curr, cursor_position=len(curr))
            return self.path_completer.get_completions(
                sub_doc, complete_event
            )
        if prev in CHOICE_FLAGS:
            return (
                Completion(choice, start_position=-len(curr))
                for choice in CHOICE_FLAGS[prev]
                if choice.startswith(curr)
            )
        return None

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor.lstrip()
        completed, curr = self._split_input(text)

        if not completed:
            yield from self._complete_top(curr)
            return

        t0 = completed[0]
        if t0 in SUBCOMMANDS and len(completed) == 1:
            yield from self._complete_subcommands(t0, curr)
            return

        cmd, flag_start = self._resolve_cmd(completed)
        if not cmd:
            return

        param_comps = self._complete_param_value(
            completed[-1], curr, complete_event
        )
        if param_comps is not None:
            yield from param_comps
            return

        yield from self._complete_flags(cmd, completed, flag_start, curr)


def build_cli_completer() -> CliCompleter:
    """Construct dynamic multi-option CLI completer."""
    return CliCompleter()


def _dispatch_to_app(argv: list[str]) -> int:
    """Execute command tokens safely in the Typer application."""
    from .cli import app

    try:
        app(argv, standalone_mode=False)
        return 0
    except (typer.Exit, SystemExit) as exc:
        code = getattr(exc, "exit_code", getattr(exc, "code", 0))
        return int(code) if code is not None else 0
    except (click.ClickException, Exception) as exc:
        if hasattr(exc, "show") and callable(getattr(exc, "show", None)):
            exc.show()
            return getattr(exc, "exit_code", 2)
        typer.echo(f"Command error: {exc}", err=True)
        return getattr(exc, "exit_code", 1)


def _show_welcome_banner(console: Console) -> None:
    """Render welcome banner for REPL session."""
    banner = Panel.fit(
        "[bold cyan]TB Detection Model Interactive Shell[/bold cyan]\n"
        "[dim]Tab completion • Shortcuts • Workflows[/dim]\n\n"
        "[bold]Shortcuts:[/bold] build, train, predict, eval, list, "
        "info, show, status\n"
        "[bold]Commands:[/bold]  wizard (guide), help, exit (quit)",
        border_style="cyan",
    )
    console.print(banner)


def _show_help(console: Console) -> None:
    """Render formatted help overview of REPL commands and shortcuts."""
    table = Table(title="Interactive Shell Commands & Shortcuts")
    table.add_column("Command / Shortcut", style="bold cyan")
    table.add_column("Target Workflow", style="green")
    table.add_column("Description")

    table.add_row("build [options]", "data build", "Build preprocessed PNGs")
    table.add_row("train [options]", "model train", "Train classifier model")
    table.add_row("predict [options]", "model predict", "Classify chest X-ray")
    table.add_row(
        "eval [options]", "model evaluate", "Evaluate model on split"
    )
    table.add_row("list [options]", "model list", "List models & checkpoints")
    table.add_row("info <name>", "model info", "Inspect model metadata")
    table.add_row(
        "bench [options]", "model benchmark", "View reference metrics"
    )
    table.add_row(
        "show [options]", "config show", "Inspect TOML configuration"
    )
    table.add_row("status [--json]", "status", "Diagnostic system status")
    table.add_row("wizard", "wizard", "Interactive guided wizard")

    table.add_section()
    table.add_row("help", "internal", "Show this commands overview")
    table.add_row("history", "internal", "Display session command history")
    table.add_row("clear / cls", "internal", "Clear terminal screen")
    table.add_row("exit / quit / q", "internal", "Exit interactive shell")

    console.print(table)
    console.print(
        "[dim]Hints: Press Tab to autocomplete commands, flags, and paths. "
        "Use Up/Down arrows to navigate history.[/dim]\n"
    )


def _show_history(
    session: PromptSession | None,
    console: Console,
    in_memory_history: list[str] | None = None,
) -> None:
    """Print executed commands history."""
    if session is not None and hasattr(session, "history"):
        strings = list(session.history.get_strings())
    else:
        strings = in_memory_history or []

    if not strings:
        console.print("[dim]No command history yet.[/dim]")
        return

    table = Table(title="Command History", show_header=True)
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Command", style="white")

    for idx, cmd in enumerate(strings, start=1):
        table.add_row(str(idx), cmd)
    console.print(table)


def execute_repl_command(
    line: str,
    console: Console,
    session: PromptSession | None = None,
    history_list: list[str] | None = None,
) -> bool:
    """Execute a single REPL command line. Return False to exit session."""
    clean_line = line.strip()
    if not clean_line or clean_line.startswith("#"):
        return True

    if history_list is not None:
        history_list.append(clean_line)

    tokens = expand_command(clean_line)
    if not tokens:
        return True

    cmd = tokens[0]
    if cmd in ("exit", "quit", "q"):
        console.print("[yellow]Exiting interactive shell. Goodbye![/yellow]")
        return False
    if cmd in ("clear", "cls"):
        console.clear()
        return True
    if cmd == "help":
        _show_help(console)
        return True
    if cmd == "history":
        _show_history(session, console, history_list)
        return True
    if cmd in ("wizard", "guide"):
        run_wizard(console)
        return True

    _dispatch_to_app(tokens)
    return True


def _run_non_interactive(input_stream, console: Console) -> None:
    """Process piped commands in non-tty or automated testing mode."""
    hist: list[str] = []
    for raw_line in input_stream:
        should_continue = execute_repl_command(
            raw_line, console, session=None, history_list=hist
        )
        if not should_continue:
            break


def _create_history(history_file: Path) -> FileHistory | InMemoryHistory:
    """Safely initialize history backing file."""
    try:
        history_file.parent.mkdir(parents=True, exist_ok=True)
        return FileHistory(str(history_file))
    except OSError as exc:
        LOGGER.debug(
            "Could not create file history at %s: %s; using in-memory",
            history_file,
            exc,
        )
        return InMemoryHistory()


REPL_STYLE = Style.from_dict({
    "prompt": "ansibrightcyan bold",
    "prompt.symbol": "ansiyellow bold",
    "completion-menu.completion": "bg:#1e293b #f8fafc",
    "completion-menu.completion.current": "bg:#0284c7 #ffffff bold",
    "completion-menu.meta.completion": "bg:#0f172a #94a3b8",
    "completion-menu.meta.completion.current": "bg:#0369a1 #e2e8f0",
    "scrollbar.background": "bg:#0f172a",
    "scrollbar.button": "bg:#38bdf8",
    "bottom-toolbar": "bg:#0f172a #94a3b8",
})


def get_prompt_text() -> HTML:
    """Return styled interactive shell prompt HTML."""
    return HTML(
        "<ansibrightcyan><b>tb-model</b></ansibrightcyan>"
        "<ansiyellow><b>&gt;</b></ansiyellow> "
    )


def _bottom_toolbar() -> HTML:
    """Return formatted bottom toolbar HTML for interactive shell."""
    return HTML(
        "<ansicyan><b>[Tab]</b></ansicyan> Autocomplete | "
        "<ansigreen><b>help</b></ansigreen> Commands | "
        "<ansiyellow><b>exit</b></ansiyellow> Quit"
    )


def start_repl(
    history_file: Path | None = None,
    interactive: bool | None = None,
    console: Console | None = None,
    input_stream=None,
) -> None:
    """Start the interactive REPL shell session."""
    out = console if console is not None else Console()
    is_tty = sys.stdin.isatty() if interactive is None else interactive

    if not is_tty or input_stream is not None:
        stream = input_stream if input_stream is not None else sys.stdin
        _run_non_interactive(stream, out)
        return

    _show_welcome_banner(out)

    hist_path = (
        Path(history_file).expanduser()
        if history_file is not None
        else DEFAULT_HISTORY_FILE
    )
    hist = _create_history(hist_path)
    completer = build_cli_completer()

    session: PromptSession = PromptSession(
        history=hist,
        completer=completer,
        bottom_toolbar=_bottom_toolbar,
        style=REPL_STYLE,
    )

    while True:
        try:
            line = session.prompt(get_prompt_text())
        except KeyboardInterrupt:
            out.print("^C")
            continue
        except EOFError:
            out.print("\n[yellow]Exiting interactive shell. Goodbye![/yellow]")
            break

        should_continue = execute_repl_command(line, out, session=session)
        if not should_continue:
            break
