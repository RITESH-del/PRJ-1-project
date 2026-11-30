"""Static results dashboard built from reports and the dataset manifest.

The dashboard is a single self-contained HTML file with no external
requests, so it can be opened from disk, served locally, or shared.
"""

from __future__ import annotations

import csv
import functools
import http.server
import json
import logging
import socketserver
import webbrowser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

TEMPLATE_PATH = Path(__file__).with_name("dashboard_template.html")
DATA_MARKER = "__DASHBOARD_DATA__"
SPLITS = ("val", "test")
METRIC_KEYS = (
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1",
    "roc_auc",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        LOGGER.warning("Could not read metrics file %s", path)
        return None


def _find_metrics(run_dir: Path, split: str) -> Path | None:
    """Find the metrics file for one run directory and split."""
    exact = run_dir / f"metrics_{split}.json"
    if exact.is_file():
        return exact
    named = sorted(run_dir.glob(f"metrics_*_{split}.json"))
    return named[0] if named else None


def _architecture(name: str) -> str:
    lowered = name.lower()
    if "dinov2" in lowered:
        return "DINOv2"
    if "densenet" in lowered:
        return "DenseNet121"
    return name.split("_")[0]


def _clean_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only the numbers the dashboard draws."""
    clean = {
        key: round(float(raw[key]), 4)
        for key in METRIC_KEYS
        if isinstance(raw.get(key), (int, float))
    }
    matrix = raw.get("confusion_matrix")
    if isinstance(matrix, list) and len(matrix) == 2:
        clean["confusion_matrix"] = [[int(v) for v in row] for row in matrix]
    return clean


def collect_runs(reports_dir: Path) -> list[dict[str, Any]]:
    """Read per-run validation and test metrics from ``reports_dir``."""
    runs: list[dict[str, Any]] = []
    if not reports_dir.is_dir():
        return runs
    for run_dir in sorted(p for p in reports_dir.iterdir() if p.is_dir()):
        run: dict[str, Any] = {
            "name": run_dir.name,
            "architecture": _architecture(run_dir.name),
        }
        for split in SPLITS:
            path = _find_metrics(run_dir, split)
            raw = _read_json(path) if path else None
            if raw:
                run[split] = _clean_metrics(raw)
        if any(split in run for split in SPLITS):
            runs.append(run)
    return runs


def collect_dataset(manifest: Path) -> dict[str, Any] | None:
    """Summarise ``manifest.csv``: counts per split, label, source."""
    if not manifest.is_file():
        return None
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_label = Counter((r["split"], r["label"]) for r in rows)
    by_source = Counter((r["split"], r["source"]) for r in rows)
    splits_per_patient: dict[str, set[str]] = {}
    for row in rows:
        splits_per_patient.setdefault(row["patient_id"], set()).add(
            row["split"]
        )
    return {
        "images": len(rows),
        "patients": len(splits_per_patient),
        "patients_in_multiple_splits": sum(
            1 for s in splits_per_patient.values() if len(s) > 1
        ),
        "labels": [
            {"split": s, "label": lab, "images": n}
            for (s, lab), n in sorted(by_label.items())
        ],
        "sources": [
            {"split": s, "source": src, "images": n}
            for (s, src), n in sorted(by_source.items())
        ],
    }


def collect_data(reports_dir: Path, manifest: Path) -> dict[str, Any]:
    """Gather everything the dashboard shows."""
    return {
        "generated": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        ),
        "runs": collect_runs(reports_dir),
        "dataset": collect_dataset(manifest),
    }


def render_html(data: dict[str, Any]) -> str:
    """Embed ``data`` into the HTML template."""
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(data).replace("</", "<\\/")
    return template.replace(DATA_MARKER, payload)


def write_dashboard(
    output: Path, reports_dir: Path, manifest: Path
) -> dict[str, Any]:
    """Build the dashboard file and return the data it contains."""
    data = collect_data(reports_dir, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(data), encoding="utf-8")
    return data


def serve(output: Path, port: int, open_browser: bool) -> None:
    """Serve the dashboard folder on localhost until interrupted."""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(output.parent),
    )
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}/{output.name}"
        print(f"Dashboard at {url}  (Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.")
