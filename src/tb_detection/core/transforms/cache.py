"""Precomputed tensor/mask caching to eliminate per-epoch CPU bottlenecks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np


class TransformCache:
    """Optional disk-backed ``.npy`` cache keyed by image path and mode."""

    def __init__(
        self,
        cache_dir: Path | str | None,
        *,
        transform_mode: str,
        target_size: tuple[int, int] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.transform_mode = transform_mode
        self.target_size = target_size
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, image_path: Path) -> Path:
        assert self.cache_dir is not None
        size_key = (
            f"{self.target_size[0]}x{self.target_size[1]}"
            if self.target_size is not None
            else "native"
        )
        key = f"{image_path.resolve()}::{self.transform_mode}::{size_key}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.npy"

    def get_or_compute(
        self,
        image_path: Path,
        compute_fn: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Load cached float32 array if available, else compute and persist."""
        if self.cache_dir is None:
            return compute_fn()
        entry = self._entry_path(image_path)
        if entry.is_file():
            return np.load(entry, allow_pickle=False)
        arr = compute_fn().astype(np.float32, copy=False)
        tmp_path = entry.with_suffix(".tmp.npy")
        np.save(tmp_path, arr, allow_pickle=False)
        tmp_path.replace(entry)
        return arr
