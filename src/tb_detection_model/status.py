"""System and dataset diagnostics and status reporting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import sys
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import torch

from .config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    ConfigFileError,
    load_config,
    load_model_config,
)


@dataclass(frozen=True)
class EnvironmentStatus:
    """Runtime environment and hardware accelerator status."""

    python_version: str
    os_name: str
    os_release: str
    platform_name: str
    torch_version: str
    cuda_available: bool
    gpu_name: str | None = None
    gpu_count: int = 0
    vram_gb: float | None = None


@dataclass(frozen=True)
class ConfigStatus:
    """Repository configuration file status."""

    path: str
    exists: bool
    valid: bool
    error: str | None = None


@dataclass(frozen=True)
class RawArchiveInfo:
    """Metadata for an individual raw dataset archive."""

    name: str
    path: str
    size_bytes: int
    size_mb: float


@dataclass(frozen=True)
class SplitInfo:
    """Sample counts for a dataset split."""

    split: str
    tb_count: int
    normal_count: int
    total_count: int


@dataclass(frozen=True)
class DataStatus:
    """Inventory of raw archives and processed splits."""

    raw_dir: str
    raw_archives: list[RawArchiveInfo]
    raw_total_size_mb: float
    processed_dir: str
    processed_exists: bool
    manifest_exists: bool
    manifest_rows: int
    splits: dict[str, SplitInfo]
    total_processed_samples: int


@dataclass(frozen=True)
class ModelSummaryInfo:
    """Summary of a trained model directory."""

    name: str
    checkpoints: list[str]
    checkpoint_count: int
    size_mb: float


@dataclass(frozen=True)
class ModelsStatus:
    """Inventory of trained models and checkpoint weights."""

    models_dir: str
    models: list[ModelSummaryInfo]
    total_models: int
    total_checkpoints: int
    total_size_mb: float


@dataclass(frozen=True)
class ReportsStatus:
    """Inventory of evaluation reports and diagnostic figures."""

    reports_dir: str
    report_files: list[str]
    metrics_files: list[str]
    figure_count: int


@dataclass(frozen=True)
class SystemStatus:
    """Combined diagnostics across environment, config, data, and models."""

    environment: EnvironmentStatus
    config: ConfigStatus
    data: DataStatus
    models: ModelsStatus
    reports: ReportsStatus


def _inspect_environment() -> EnvironmentStatus:
    """Inspect Python, OS, Torch, and CUDA hardware environment."""
    cuda_avail = torch.cuda.is_available()
    gpu_name: str | None = None
    gpu_count = 0
    vram_gb: float | None = None
    if cuda_avail:
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_memory
        vram_gb = round(total_mem / (1024**3), 2)

    return EnvironmentStatus(
        python_version=sys.version.split()[0],
        os_name=platform.system(),
        os_release=platform.release(),
        platform_name=platform.platform(),
        torch_version=torch.__version__,
        cuda_available=cuda_avail,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        vram_gb=vram_gb,
    )


def _inspect_config(config_path: Path) -> ConfigStatus:
    """Verify presence and validity of TOML configuration."""
    if not config_path.is_file():
        return ConfigStatus(
            path=str(config_path),
            exists=False,
            valid=False,
            error="Configuration file not found",
        )
    try:
        load_config(config_path)
        load_model_config(config_path)
        return ConfigStatus(
            path=str(config_path),
            exists=True,
            valid=True,
            error=None,
        )
    except (ConfigFileError, Exception) as exc:
        return ConfigStatus(
            path=str(config_path),
            exists=True,
            valid=False,
            error=str(exc),
        )


def _inspect_raw_data(
    raw_dir: Path,
) -> tuple[list[RawArchiveInfo], float]:
    """Scan raw archives directory and calculate sizes."""
    if not raw_dir.is_dir():
        return [], 0.0

    archives: list[RawArchiveInfo] = []
    total_bytes = 0
    for p in sorted(raw_dir.glob("*.zip")):
        if p.is_file():
            size = p.stat().st_size
            total_bytes += size
            archives.append(
                RawArchiveInfo(
                    name=p.name,
                    path=str(p),
                    size_bytes=size,
                    size_mb=round(size / (1024 * 1024), 2),
                )
            )
    return archives, round(total_bytes / (1024 * 1024), 2)


def _count_split_images(split_dir: Path, split_name: str) -> SplitInfo:
    """Count TB and Normal PNG images in a split directory."""
    if not split_dir.is_dir():
        return SplitInfo(
            split=split_name, tb_count=0, normal_count=0, total_count=0
        )
    tb_dir = split_dir / "TB"
    norm_dir = split_dir / "Normal"
    tb_count = len(list(tb_dir.glob("*.png"))) if tb_dir.is_dir() else 0
    norm_count = len(list(norm_dir.glob("*.png"))) if norm_dir.is_dir() else 0
    return SplitInfo(
        split=split_name,
        tb_count=tb_count,
        normal_count=norm_count,
        total_count=tb_count + norm_count,
    )


def _count_manifest_rows(manifest_path: Path) -> int:
    """Count non-header records in manifest CSV."""
    if not manifest_path.is_file():
        return 0
    with open(manifest_path, encoding="utf-8") as f:
        lines = sum(1 for _ in f)
    return max(0, lines - 1)


def _inspect_data(
    raw_dir: Path,
    processed_dir: Path,
) -> DataStatus:
    """Collect dataset inventory across raw and processed directories."""
    archives, raw_size_mb = _inspect_raw_data(raw_dir)
    manifest_path = processed_dir / "manifest.csv"
    manifest_rows = _count_manifest_rows(manifest_path)

    splits: dict[str, SplitInfo] = {}
    total_processed = 0
    for split_name in ("train", "val", "test"):
        info = _count_split_images(processed_dir / split_name, split_name)
        splits[split_name] = info
        total_processed += info.total_count

    return DataStatus(
        raw_dir=str(raw_dir),
        raw_archives=archives,
        raw_total_size_mb=raw_size_mb,
        processed_dir=str(processed_dir),
        processed_exists=processed_dir.is_dir(),
        manifest_exists=manifest_path.is_file(),
        manifest_rows=manifest_rows,
        splits=splits,
        total_processed_samples=total_processed,
    )


def _inspect_models(models_dir: Path) -> ModelsStatus:
    """Scan trained model directories and checkpoint files."""
    if not models_dir.is_dir():
        return ModelsStatus(
            models_dir=str(models_dir),
            models=[],
            total_models=0,
            total_checkpoints=0,
            total_size_mb=0.0,
        )

    model_list: list[ModelSummaryInfo] = []
    total_ckpts = 0
    total_bytes = 0

    for d in sorted(models_dir.iterdir()):
        if not d.is_dir():
            continue
        ckpts: list[str] = []
        dir_bytes = 0
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix in (".pt", ".safetensors", ".bin"):
                ckpts.append(p.name)
                dir_bytes += p.stat().st_size
        total_ckpts += len(ckpts)
        total_bytes += dir_bytes
        model_list.append(
            ModelSummaryInfo(
                name=d.name,
                checkpoints=ckpts,
                checkpoint_count=len(ckpts),
                size_mb=round(dir_bytes / (1024 * 1024), 2),
            )
        )

    return ModelsStatus(
        models_dir=str(models_dir),
        models=model_list,
        total_models=len(model_list),
        total_checkpoints=total_ckpts,
        total_size_mb=round(total_bytes / (1024 * 1024), 2),
    )


def _inspect_reports(reports_dir: Path) -> ReportsStatus:
    """Scan reports directory for evaluation reports and figures."""
    if not reports_dir.is_dir():
        return ReportsStatus(
            reports_dir=str(reports_dir),
            report_files=[],
            metrics_files=[],
            figure_count=0,
        )

    md_files = sorted(p.name for p in reports_dir.glob("*.md"))
    json_files = sorted(p.name for p in reports_dir.glob("*.json"))
    fig_count = sum(1 for _ in reports_dir.rglob("*.png"))

    return ReportsStatus(
        reports_dir=str(reports_dir),
        report_files=md_files,
        metrics_files=json_files,
        figure_count=fig_count,
    )


def get_system_status(project_root: Path | None = None) -> SystemStatus:
    """Gather diagnostic status of the environment, data, and models."""
    root = project_root if project_root is not None else PROJECT_ROOT
    env_status = _inspect_environment()
    cfg_path = root / "tb-detection.toml"
    cfg_status = _inspect_config(
        cfg_path if cfg_path.exists() else DEFAULT_CONFIG_PATH
    )
    data_status = _inspect_data(
        root / "data" / "raw", root / "data" / "processed"
    )
    models_status = _inspect_models(root / "models")
    reports_status = _inspect_reports(root / "reports")

    return SystemStatus(
        environment=env_status,
        config=cfg_status,
        data=data_status,
        models=models_status,
        reports=reports_status,
    )


def format_status_dict(status: SystemStatus) -> dict[str, Any]:
    """Convert SystemStatus dataclass hierarchy into a serializable dict."""
    return {
        "environment": {
            "python_version": status.environment.python_version,
            "os": status.environment.os_name,
            "os_release": status.environment.os_release,
            "platform": status.environment.platform_name,
            "torch_version": status.environment.torch_version,
            "cuda_available": status.environment.cuda_available,
            "gpu_name": status.environment.gpu_name,
            "gpu_count": status.environment.gpu_count,
            "vram_gb": status.environment.vram_gb,
        },
        "config": {
            "path": status.config.path,
            "exists": status.config.exists,
            "valid": status.config.valid,
            "error": status.config.error,
        },
        "data": {
            "raw_dir": status.data.raw_dir,
            "raw_archives_count": len(status.data.raw_archives),
            "raw_total_size_mb": status.data.raw_total_size_mb,
            "raw_archives": [
                {
                    "name": a.name,
                    "size_bytes": a.size_bytes,
                    "size_mb": a.size_mb,
                }
                for a in status.data.raw_archives
            ],
            "processed_dir": status.data.processed_dir,
            "processed_exists": status.data.processed_exists,
            "manifest_exists": status.data.manifest_exists,
            "manifest_rows": status.data.manifest_rows,
            "splits": {
                name: {
                    "tb": s.tb_count,
                    "normal": s.normal_count,
                    "total": s.total_count,
                }
                for name, s in status.data.splits.items()
            },
            "total_processed_samples": status.data.total_processed_samples,
        },
        "models": {
            "models_dir": status.models.models_dir,
            "total_models": status.models.total_models,
            "total_checkpoints": status.models.total_checkpoints,
            "total_size_mb": status.models.total_size_mb,
            "models": [
                {
                    "name": m.name,
                    "checkpoint_count": m.checkpoint_count,
                    "size_mb": m.size_mb,
                    "checkpoints": m.checkpoints,
                }
                for m in status.models.models
            ],
        },
        "reports": {
            "reports_dir": status.reports.reports_dir,
            "report_files": status.reports.report_files,
            "metrics_files": status.reports.metrics_files,
            "figure_count": status.reports.figure_count,
        },
    }


def _render_env_table(env: EnvironmentStatus) -> Table:
    """Render environment status table."""
    table = Table(title="Environment & Hardware", show_header=True)
    table.add_column("Property", style="bold cyan")
    table.add_column("Value", style="green")

    table.add_row("Python Version", env.python_version)
    table.add_row("Operating System", f"{env.os_name} ({env.os_release})")
    table.add_row("Platform", env.platform_name)
    table.add_row("PyTorch Version", env.torch_version)

    if env.cuda_available:
        gpu_desc = f"{env.gpu_name} ({env.gpu_count} device)"
        if env.vram_gb:
            gpu_desc += f", {env.vram_gb} GB VRAM"
        table.add_row("CUDA Hardware", gpu_desc)
    else:
        table.add_row("CUDA Hardware", "Not Available (CPU mode)")
    return table


def _render_config_table(cfg: ConfigStatus) -> Table:
    """Render configuration status table."""
    table = Table(title="Configuration File", show_header=True)
    table.add_column("Property", style="bold cyan")
    table.add_column("Value")

    table.add_row("Path", cfg.path)
    exists_str = "[green]Yes[/green]" if cfg.exists else "[red]No[/red]"
    table.add_row("File Exists", exists_str)

    if cfg.exists:
        valid_str = (
            "[green]Valid[/green]" if cfg.valid else "[red]Invalid[/red]"
        )
        table.add_row("Validation", valid_str)
        if cfg.error:
            table.add_row("Error", f"[red]{cfg.error}[/red]")
    return table


def _render_data_table(data: DataStatus) -> Table:
    """Render dataset inventory table."""
    table = Table(title="Dataset Inventory", show_header=True)
    table.add_column("Split / Component", style="bold cyan")
    table.add_column("TB Samples", justify="right")
    table.add_column("Normal Samples", justify="right")
    table.add_column("Total Samples", justify="right", style="bold")

    for split_name, s in data.splits.items():
        table.add_row(
            split_name.capitalize(),
            str(s.tb_count),
            str(s.normal_count),
            str(s.total_count),
        )

    table.add_section()
    table.add_row(
        "Total Processed",
        "",
        "",
        str(data.total_processed_samples),
    )
    raw_summary = (
        f"{len(data.raw_archives)} archives ({data.raw_total_size_mb} MB)"
    )
    table.add_row("Raw Archives", "", "", raw_summary)
    manifest_summary = (
        f"{data.manifest_rows} rows"
        if data.manifest_exists
        else "Missing"
    )
    table.add_row("Manifest CSV", "", "", manifest_summary)
    return table


def _render_models_table(models: ModelsStatus) -> Table:
    """Render trained models inventory table."""
    table = Table(title="Models Inventory", show_header=True)
    table.add_column("Model Name", style="bold cyan")
    table.add_column("Checkpoints", justify="right")
    table.add_column("Size (MB)", justify="right")
    table.add_column("Files")

    for m in models.models:
        files_str = ", ".join(m.checkpoints) if m.checkpoints else "None"
        table.add_row(
            m.name,
            str(m.checkpoint_count),
            f"{m.size_mb:.1f}",
            files_str,
        )

    table.add_section()
    table.add_row(
        f"Total ({models.total_models} models)",
        str(models.total_checkpoints),
        f"{models.total_size_mb:.1f}",
        "",
    )
    return table


def _render_reports_table(reports: ReportsStatus) -> Table:
    """Render evaluation reports inventory table."""
    table = Table(title="Reports Inventory", show_header=True)
    table.add_column("Category", style="bold cyan")
    table.add_column("Count", justify="right")
    table.add_column("Files")

    table.add_row(
        "Evaluation Reports (.md)",
        str(len(reports.report_files)),
        ", ".join(reports.report_files) if reports.report_files else "None",
    )
    table.add_row(
        "Metrics JSON Files",
        str(len(reports.metrics_files)),
        ", ".join(reports.metrics_files) if reports.metrics_files else "None",
    )
    table.add_row(
        "Generated Figures (.png)",
        str(reports.figure_count),
        f"{reports.figure_count} figures in {reports.reports_dir}",
    )
    return table


def format_status_rich(
    status: SystemStatus, console: Console | None = None
) -> None:
    """Print formatted rich diagnostic panels and tables to console."""
    out = console if console is not None else Console()
    banner = Panel.fit(
        "[bold cyan]TB Detection Model - System Diagnostics[/bold cyan]\n"
        "[dim]Repository health, hardware, dataset, and models[/dim]",
        border_style="cyan",
    )
    out.print(banner)
    out.print(_render_env_table(status.environment))
    out.print(_render_config_table(status.config))
    out.print(_render_data_table(status.data))
    out.print(_render_models_table(status.models))
    out.print(_render_reports_table(status.reports))
