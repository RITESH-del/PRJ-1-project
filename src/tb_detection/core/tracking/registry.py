"""Run directory tracking and Section 14 results_index.json builder."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

REQUIRED_METRICS_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "run_id",
        "approach",
        "model",
        "split",
        "test_sources",
        "train_sources",
        "threshold",
        "overall",
        "per_source",
        "calibration",
        "threshold_drift",
        "flags",
        "provenance",
    }
)


def make_run_id(
    *,
    approach: str,
    model: str,
    pretraining: str,
    augmentation: str,
    depth: str,
    split_scheme: str,
    seed: int,
) -> str:
    """Format canonical Section 14.1 ``run_id``."""
    clean_model = model.split("/")[-1].replace("-", "_").lower()
    return (
        f"{approach}__{clean_model}__{pretraining}__{augmentation}"
        f"__{depth}__{split_scheme}__s{seed}"
    )


def ensure_run_dir(results_root: Path, approach: str, run_id: str) -> Path:
    """Create run folder layout under ``results/<approach>/<run_id>``."""
    run_dir = results_root / approach / run_id
    for sub in ("logs", "gradcam", "checkpoints"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def validate_metrics_schema(metrics: dict[str, Any]) -> list[str]:
    """Validate Section 14.2 ``metrics.json`` required fields."""
    errors: list[str] = []
    missing = sorted(REQUIRED_METRICS_KEYS - set(metrics.keys()))
    if missing:
        errors.append(f"Missing required keys: {missing}")

    per_source = metrics.get("per_source")
    if not isinstance(per_source, dict) or not per_source:
        errors.append("per_source must be a non-empty mapping")

    split_info = metrics.get("split")
    if not isinstance(split_info, dict) or "leakage_check" not in split_info:
        errors.append("split.leakage_check is required")

    provenance = metrics.get("provenance")
    if not isinstance(provenance, dict) or "git_commit" not in provenance:
        errors.append("provenance.git_commit is required")
    return errors


def _read_optional_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _collect_statuses(results_root: Path) -> list[dict[str, Any]]:
    statuses: list[dict[str, Any]] = []
    if not results_root.is_dir():
        return statuses
    for st_file in sorted(results_root.rglob("status.json")):
        payload = _read_optional_json(st_file)
        if isinstance(payload, dict):
            if "approach" not in payload:
                parts = st_file.relative_to(results_root).parts
                if len(parts) >= 2:
                    payload["approach"] = parts[0].split("_")[0]
            statuses.append(payload)
    return statuses


def _collect_splits(splits_root: Path) -> list[dict[str, Any]]:
    splits: list[dict[str, Any]] = []
    if not splits_root.is_dir():
        return splits
    for sref in sorted(splits_root.rglob("split_ref.json")):
        payload = _read_optional_json(sref)
        if isinstance(payload, dict):
            splits.append(payload)
    return splits


def build_results_index(
    results_root: Path,
    output_path: Path | None = None,
    *,
    splits_root: Path | None = None,
) -> dict[str, Any]:
    """Scan ``results/``, validate every ``metrics.json``, and write index."""
    runs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    run_details: dict[str, dict[str, Any]] = {}

    if results_root.is_dir():
        for metrics_file in sorted(results_root.rglob("metrics.json")):
            run_dir = metrics_file.parent
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(
                    {
                        "path": str(metrics_file),
                        "error": f"Invalid JSON: {exc}",
                    }
                )
                continue

            if not isinstance(data, dict):
                errors.append(
                    {
                        "path": str(metrics_file),
                        "error": "Top-level must be object",
                    }
                )
                continue

            schema_errors = validate_metrics_schema(data)
            if schema_errors:
                errors.append(
                    {
                        "path": str(metrics_file),
                        "error": "; ".join(schema_errors),
                    }
                )
                continue

            rid = data["run_id"]
            runs.append(
                {
                    "run_id": rid,
                    "approach": data["approach"],
                    "model": data["model"],
                    "scheme": data["split"].get("scheme", ""),
                    "test_sources": data.get("test_sources", []),
                    "calibration": data.get("calibration", {}),
                    "overall": data["overall"],
                    "per_source": data["per_source"],
                    "flags": data.get("flags", {}),
                    "path": str(run_dir),
                }
            )
            run_details[rid] = {
                "metrics": data,
                "curves": _read_optional_json(run_dir / "curves.json"),
                "calibration": _read_optional_json(
                    run_dir / "calibration.json"
                ),
                "errors": _read_optional_json(run_dir / "errors.json"),
            }

    statuses = _collect_statuses(results_root)
    splits_dir = splits_root or Path("data/v2/splits")
    splits = _collect_splits(splits_dir)

    index_payload = {
        "runs": runs,
        "errors": errors,
        "statuses": statuses,
        "splits": splits,
        "run_details": run_details,
    }
    target = output_path or (results_root / "results_index.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
    )
    return index_payload


def export_static_dashboard_html(
    dashboard_dir: Path,
    index_payload: dict[str, Any],
    out_html: Path,
) -> Path:
    """Bundle ``dashboard/`` CSS, JS, and ``results_index`` into one HTML."""
    idx_html = (dashboard_dir / "index.html").read_text(encoding="utf-8")
    css = (dashboard_dir / "styles.css").read_text(encoding="utf-8")
    js = (dashboard_dir / "app.js").read_text(encoding="utf-8")
    data_json = json.dumps(index_payload)

    bundled = idx_html.replace(
        '<link rel="stylesheet" href="styles.css">',
        f"<style>{css}</style>",
    )
    bundled = bundled.replace(
        '<script id="embedded-data" type="application/json">null</script>',
        f'<script id="embedded-data" type="application/json">'
        f"{data_json}</script>",
    )
    bundled = bundled.replace(
        '<script src="app.js"></script>',
        f"<script>{js}</script>",
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(bundled, encoding="utf-8")
    return out_html
