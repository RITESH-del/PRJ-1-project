"""Interactive step-by-step guided wizard for TB Detection workflows."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
import typer

from .config import PROJECT_ROOT


def _find_default_image() -> str:
    """Find a sensible default chest X-ray image path."""
    preferred = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "test"
        / "Normal"
        / "00000002_000.png"
    )
    if preferred.is_file():
        return str(preferred)

    test_dir = PROJECT_ROOT / "data" / "processed" / "test"
    if test_dir.is_dir():
        for png in test_dir.rglob("*.png"):
            return str(png)
    return "data/processed/test/Normal/00000002_000.png"


def _find_default_model() -> str:
    """Find a sensible default model directory or Hugging Face ID."""
    for candidate in ("dinov2_518", "dinov2_top2", "dinov2", "densenet121"):
        ckpt = PROJECT_ROOT / "models" / candidate / "best_model.pt"
        if ckpt.is_file():
            return f"models/{candidate}"
    return "facebook/dinov2-small"


def _dispatch_cli(argv: list[str]) -> int:
    """Safely dispatch command arguments into the Typer application."""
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
        typer.echo(f"Execution error: {exc}", err=True)
        return getattr(exc, "exit_code", 1)


def _prompt_predict(console: Console) -> list[str] | None:
    """Prompt for image classification arguments."""
    console.print(
        "\n[bold cyan]Step 1: Classify Chest X-Ray Image[/bold cyan]"
    )
    def_img = _find_default_image()
    img_path_str = Prompt.ask("Path to chest X-ray image", default=def_img)
    img_path = Path(img_path_str).expanduser()
    if not img_path.is_file():
        console.print(
            f"[yellow]Warning: '{img_path_str}' not found on disk.[/yellow]"
        )
        if not Confirm.ask("Proceed with this path anyway?", default=False):
            return None

    def_model = _find_default_model()
    model_path = Prompt.ask(
        "Model directory or checkpoint path", default=def_model
    )
    device = Prompt.ask(
        "Compute device ('auto', 'cpu', 'cuda')",
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )

    args = [
        "model",
        "predict",
        "--image",
        str(img_path),
        "--model-path",
        model_path,
        "--device",
        device,
    ]

    cmd_str = f"tb-detection-model {' '.join(args)}"
    console.print(f"\n[dim]Planned command: {cmd_str}[/dim]")
    if not Confirm.ask("Execute prediction now?", default=True):
        return None
    return args


def _prompt_build_dataset(console: Console) -> list[str] | None:
    """Prompt for dataset-building pipeline parameters."""
    console.print(
        "\n[bold cyan]Step 2: Build Patient-Grouped Dataset[/bold cyan]"
    )
    in_dir = Prompt.ask("Input raw archives directory", default="data/raw")
    out_dir = Prompt.ask(
        "Output processed directory", default="data/processed"
    )
    train_r = Prompt.ask("Train split ratio", default="0.70")
    val_r = Prompt.ask("Validation split ratio", default="0.15")
    test_r = Prompt.ask("Test split ratio", default="0.15")

    args = [
        "data",
        "build",
        "--input-dir",
        in_dir,
        "--output-dir",
        out_dir,
        "--train-ratio",
        train_r,
        "--val-ratio",
        val_r,
        "--test-ratio",
        test_r,
    ]

    cmd_str = f"tb-detection-model {' '.join(args)}"
    console.print(f"\n[dim]Planned command: {cmd_str}[/dim]")
    if not Confirm.ask("Execute dataset build now?", default=True):
        return None
    return args


def _prompt_train_model(console: Console) -> list[str] | None:
    """Prompt for model training configuration."""
    console.print("\n[bold cyan]Step 3: Train TB Detection Model[/bold cyan]")
    model_name = Prompt.ask(
        "Model architecture",
        default="facebook/dinov2-small",
        choices=["facebook/dinov2-small", "densenet121"],
    )
    out_dir = Prompt.ask(
        "Output directory for checkpoints", default="models/dinov2_wizard"
    )
    epochs = Prompt.ask("Training epochs", default="5")
    batch_size = Prompt.ask("Batch size", default="32")
    lr = Prompt.ask("Learning rate", default="1e-4")
    freeze = Confirm.ask("Freeze backbone (linear probe)?", default=False)

    args = [
        "model",
        "train",
        "--model-name",
        model_name,
        "--output-dir",
        out_dir,
        "--epochs",
        epochs,
        "--batch-size",
        batch_size,
        "--lr",
        lr,
    ]
    if freeze:
        args.append("--freeze-backbone")

    cmd_str = f"tb-detection-model {' '.join(args)}"
    console.print(f"\n[dim]Planned command: {cmd_str}[/dim]")
    if not Confirm.ask("Start model training now?", default=True):
        return None
    return args


def _prompt_evaluate_model(console: Console) -> list[str] | None:
    """Prompt for model evaluation parameters."""
    console.print(
        "\n[bold cyan]Step 4: Evaluate Model Checkpoint[/bold cyan]"
    )
    def_model = _find_default_model()
    model_path = Prompt.ask("Model path or directory", default=def_model)
    split = Prompt.ask(
        "Dataset split to evaluate",
        default="test",
        choices=["test", "val", "train"],
    )
    batch_size = Prompt.ask("Batch size", default="32")
    device = Prompt.ask(
        "Compute device ('auto', 'cpu', 'cuda')",
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )

    args = [
        "model",
        "evaluate",
        "--model-path",
        model_path,
        "--split",
        split,
        "--batch-size",
        batch_size,
        "--device",
        device,
    ]

    cmd_str = f"tb-detection-model {' '.join(args)}"
    console.print(f"\n[dim]Planned command: {cmd_str}[/dim]")
    if not Confirm.ask("Run model evaluation now?", default=True):
        return None
    return args


def _prompt_status(console: Console) -> list[str] | None:
    """Prompt for system status options."""
    console.print(
        "\n[bold cyan]Step 5: System & Dataset Diagnostics[/bold cyan]"
    )
    use_json = Confirm.ask("Output diagnostics as JSON?", default=False)
    args = ["status"]
    if use_json:
        args.append("--json")
    return args


def _render_menu(console: Console) -> None:
    """Render the wizard main action menu."""
    banner = Panel.fit(
        "[bold cyan]TB Detection Model - Guided Wizard[/bold cyan]\n"
        "[dim]Step-by-step dataset building, training, and inference[/dim]",
        border_style="cyan",
    )
    console.print(banner)
    console.print("[bold]Select an action to perform:[/bold]")
    console.print("  [green]1.[/green] Classify chest X-ray image (predict)")
    console.print("  [green]2.[/green] Build dataset from raw archives")
    console.print("  [green]3.[/green] Train detection model (train)")
    console.print("  [green]4.[/green] Evaluate checkpoint (evaluate)")
    console.print("  [green]5.[/green] Inspect diagnostics (status)")
    console.print("  [green]6.[/green] Exit wizard\n")


def _execute_choice(choice: str, console: Console) -> bool:
    """Execute the user-selected wizard workflow. Return False to exit."""
    actions = {
        "1": _prompt_predict,
        "2": _prompt_build_dataset,
        "3": _prompt_train_model,
        "4": _prompt_evaluate_model,
        "5": _prompt_status,
    }
    if choice in ("6", "q", "exit", "quit"):
        console.print("[yellow]Exiting wizard. Goodbye![/yellow]")
        return False

    handler = actions.get(choice)
    if handler is None:
        console.print(f"[red]Invalid choice '{choice}'.[/red]")
        return True

    cmd_args = handler(console)
    if cmd_args:
        console.print(f"\n[green]Running: {' '.join(cmd_args)}[/green]\n")
        _dispatch_cli(cmd_args)
    return True


def run_wizard(console: Console | None = None) -> None:
    """Run interactive step-by-step wizard loop."""
    out = console if console is not None else Console()
    while True:
        _render_menu(out)
        choice = Prompt.ask(
            "Enter choice [1-6]",
            choices=["1", "2", "3", "4", "5", "6", "q", "exit"],
            default="1",
        )
        should_continue = _execute_choice(choice, out)
        if not should_continue:
            break
        if not Confirm.ask("\nPerform another action?", default=False):
            out.print("[yellow]Exiting wizard. Goodbye![/yellow]")
            break
