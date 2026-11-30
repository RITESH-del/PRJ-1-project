"""Deterministic seeding, DataLoader workers, and environment provenance."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


def set_deterministic_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + all CUDA devices).

    When ``deterministic=True``, enables ``cudnn.deterministic`` and
    ``torch.use_deterministic_algorithms(True, warn_only=True)``. Note that
    deterministic cuDNN kernels disable autotuning (``cudnn.benchmark=False``)
    and may reduce throughput by ~5-15% on convolutions/attention.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            LOGGER.warning(
                "Could not enable deterministic algorithms: %s", exc
            )


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initialization function."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded PyTorch CPU generator for DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def get_git_commit(repo_root: Path | None = None) -> str:
    """Return short or full HEAD git SHA, or 'unknown' if unavailable."""
    cwd = str(repo_root) if repo_root else None
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_package_versions(
    packages: tuple[str, ...] = (
        "torch",
        "torchvision",
        "transformers",
        "timm",
        "torchxrayvision",
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
    ),
) -> dict[str, str]:
    """Capture installed versions for key scientific packages."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def compute_split_hash(items: Iterable[tuple[str, str]]) -> str:
    """Compute SHA-256 over sorted ``(relative_id, split)`` tuples."""
    ordered = sorted((str(item_id), str(split)) for item_id, split in items)
    payload = "\n".join(f"{item_id}|{split}" for item_id, split in ordered)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def capture_environment_metadata(
    *,
    seed: int,
    deterministic: bool,
    split_hash: str = "",
    config_hash: str = "",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build JSON-serializable reproducibility and environment provenance."""
    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(repo_root),
        "seed": seed,
        "deterministic": deterministic,
        "deterministic_cost_note": (
            "cudnn.benchmark=False & deterministic_algorithms(warn_only=True)"
            if deterministic
            else "standard non-deterministic kernels"
        ),
        "split_hash": split_hash,
        "config_hash": config_hash,
        "cuda_available": torch.cuda.is_available(),
        "device_name": gpu_name,
        "packages": get_package_versions(),
    }


def save_env_json(metadata: dict[str, Any], output_path: Path) -> Path:
    """Write ``env.json`` provenance artifact."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return output_path
