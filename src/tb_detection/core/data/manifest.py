"""Canonical manifest IO, schema validation, and class balance logging."""

from __future__ import annotations

import csv
import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

LOGGER = logging.getLogger(__name__)

CANONICAL_MANIFEST_FIELDS: tuple[str, ...] = (
    "filename",
    "label",
    "split",
    "patient_id",
    "source",
    "hospital",
)


def write_manifest_csv(
    manifest_path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] = CANONICAL_MANIFEST_FIELDS,
) -> Path:
    """Write deterministically sorted ``manifest.csv``."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda row: str(row.get("filename", "")))
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow(
                {field: row.get(field, "") for field in fieldnames}
            )
    return manifest_path


def write_manifest_parquet(
    parquet_path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Write canonical ``manifest.parquet`` using pandas/pyarrow."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda row: str(row.get("filename", "")))
    frame = pd.DataFrame(sorted_rows)
    frame.to_parquet(parquet_path, index=False)
    return parquet_path


def load_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    """Load manifest rows from CSV or Parquet."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if manifest_path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(manifest_path)
        return [
            {str(k): str(v) for k, v in row.items()}
            for row in frame.to_dict(orient="records")
        ]
    with manifest_path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def compute_manifest_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    """Return SHA-256 hash of sorted (filename, split, label, hospital)."""
    tuples = sorted(
        (
            str(r.get("filename", "")),
            str(r.get("split", "")),
            str(r.get("label", "")),
            str(r.get("hospital", r.get("source", ""))),
        )
        for r in rows
    )
    payload = "\n".join("|".join(item) for item in tuples).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def summarize_source_class_balance(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Return nested dict ``split -> source_or_hospital -> label -> count``."""
    summary: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    for row in rows:
        split = str(row.get("split", "unknown"))
        src = str(row.get("hospital") or row.get("source") or "unknown")
        label = str(row.get("label", "unknown"))
        summary[split][src][label] += 1
    return {
        split: {src: dict(lbls) for src, lbls in sorted(srcs.items())}
        for split, srcs in sorted(summary.items())
    }


def log_source_class_balance(
    rows: Sequence[Mapping[str, Any]],
    logger: logging.Logger = LOGGER,
) -> dict[str, dict[str, dict[str, int]]]:
    """Log per-split and per-source/hospital class balance."""
    summary = summarize_source_class_balance(rows)
    for split, sources in summary.items():
        parts = [
            f"{src}={dict(sorted(lbls.items()))}"
            for src, lbls in sources.items()
        ]
        logger.info(
            "Split '%s' per-source balance: %s", split, "; ".join(parts)
        )
    return summary
