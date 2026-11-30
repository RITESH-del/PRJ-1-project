"""Tests for the static results dashboard."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from typer.testing import CliRunner

from tb_detection_model import dashboard
from tb_detection_model.cli import app


def _metrics(auc: float) -> dict:
    return {
        "accuracy": 0.7,
        "precision": 0.7,
        "sensitivity": 0.6,
        "specificity": 0.8,
        "f1": 0.65,
        "roc_auc": auc,
        "confusion_matrix": [[8, 2], [4, 6]],
        "classification_report": {"ignored": 1},
    }


def _make_reports(root: Path) -> Path:
    reports = root / "reports"
    run = reports / "dinov2_top2"
    run.mkdir(parents=True)
    (run / "metrics_val.json").write_text(json.dumps(_metrics(0.7)))
    (run / "metrics_dinov2_test.json").write_text(json.dumps(_metrics(0.8)))
    (reports / "empty_run").mkdir()
    return reports


def _make_manifest(root: Path) -> Path:
    path = root / "manifest.csv"
    rows = [
        ("a.png", "TB", "train", "p1", "nih"),
        ("b.png", "Normal", "train", "p2", "nih"),
        ("c.png", "TB", "test", "p3", "shenzen"),
        ("d.png", "Normal", "val", "p3", "shenzen"),
    ]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "label", "split", "patient_id", "source"])
        writer.writerows(rows)
    return path


def test_collect_runs_reads_both_name_styles(tmp_path: Path) -> None:
    runs = dashboard.collect_runs(_make_reports(tmp_path))
    assert [r["name"] for r in runs] == ["dinov2_top2"]
    run = runs[0]
    assert run["architecture"] == "DINOv2"
    assert run["test"]["roc_auc"] == 0.8
    assert run["val"]["roc_auc"] == 0.7
    assert "classification_report" not in run["test"]
    assert run["test"]["confusion_matrix"] == [[8, 2], [4, 6]]


def test_collect_runs_missing_dir(tmp_path: Path) -> None:
    assert dashboard.collect_runs(tmp_path / "nope") == []


def test_collect_dataset_counts_and_leakage(tmp_path: Path) -> None:
    data = dashboard.collect_dataset(_make_manifest(tmp_path))
    assert data["images"] == 4
    assert data["patients"] == 3
    assert data["patients_in_multiple_splits"] == 1
    assert {"split": "train", "label": "TB", "images": 1} in data["labels"]


def test_collect_dataset_missing_manifest(tmp_path: Path) -> None:
    assert dashboard.collect_dataset(tmp_path / "none.csv") is None


def test_write_dashboard_embeds_data(tmp_path: Path) -> None:
    out = tmp_path / "out" / "index.html"
    data = dashboard.write_dashboard(
        out, _make_reports(tmp_path), _make_manifest(tmp_path)
    )
    html = out.read_text(encoding="utf-8")
    assert dashboard.DATA_MARKER not in html
    match = re.search(r"const DATA = (\{.*?\});\n", html, re.S)
    assert match
    assert json.loads(match.group(1).replace("<\\/", "</")) == data


def test_cli_dashboard_writes_file(tmp_path: Path) -> None:
    reports = _make_reports(tmp_path)
    out = tmp_path / "dash.html"
    result = CliRunner().invoke(
        app,
        [
            "dashboard",
            "--output", str(out),
            "--reports-dir", str(reports),
            "--manifest", str(_make_manifest(tmp_path)),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.is_file()
    assert "1 runs" in result.output
