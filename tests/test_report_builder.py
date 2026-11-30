"""Unit tests for the Section 16.1 report builder."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from tb_detection.cli import app
from tb_detection.core.eval.report_builder import (
    generate_final_report,
    update_readme_results,
)

RUNNER = CliRunner()


def test_generate_final_report_from_index(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    index = {
        "runs": [
            {
                "run_id": "a1_best_s42",
                "approach": "a1_pooled",
                "model": "dinov2-small",
                "scheme": "pooled",
                "overall": {
                    "accuracy": {"value": 0.962, "ci95": [0.95, 0.974]},
                    "roc_auc": {"value": 0.992, "ci95": [0.985, 0.998]},
                    "sensitivity": {"value": 0.96},
                    "specificity": {"value": 0.964},
                },
                "per_source": {
                    "nih": {"accuracy": {"value": 0.98}},
                    "shenzhen": {"accuracy": {"value": 0.88}},
                },
                "calibration": {"ece_before": 0.04, "ece_after": 0.015},
                "flags": {"contaminated_sources": []},
                "split": {"scheme": "pooled"},
            },
            {
                "run_id": "a3_xrv_all_loso_nih_s42",
                "approach": "a3_foundation",
                "model": "xrv/densenet121-res224-all",
                "scheme": "loso_nih",
                "test_sources": ["nih"],
                "overall": {
                    "accuracy": {"value": 0.91},
                    "roc_auc": {"value": 0.95},
                    "sensitivity": {"value": 0.9},
                    "specificity": {"value": 0.92},
                },
                "per_source": {"nih": {"accuracy": {"value": 0.91}}},
                "calibration": {"ece_before": 0.03, "ece_after": 0.02},
                "flags": {"contaminated_sources": ["nih"]},
                "split": {"scheme": "loso_nih"},
            },
            {
                "run_id": "a2_sz_s42",
                "approach": "a2_loso",
                "model": "xrv/densenet121-res224-all",
                "scheme": "loso_shenzhen",
                "test_sources": ["shenzhen"],
                "overall": {
                    "accuracy": {"value": 0.84},
                    "roc_auc": {"value": 0.91},
                    "sensitivity": {"value": 0.83},
                    "specificity": {"value": 0.85},
                },
                "per_source": {"shenzhen": {"accuracy": {"value": 0.84}}},
                "calibration": {"ece_before": 0.06, "ece_after": 0.025},
                "flags": {"contaminated_sources": []},
                "split": {"scheme": "loso_shenzhen"},
            },
        ],
        "errors": [],
        "statuses": [],
    }
    (results / "results_index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    out_md = tmp_path / "final_report.md"
    generate_final_report(results, out_md)
    text = out_md.read_text(encoding="utf-8")
    assert "## 1. Executive Summary" in text
    assert "## 12. Research-Use-Only Statement" in text
    assert "CONTAM:nih" in text
    assert "<90%:shenzhen" in text
    assert "a1_best_s42" in text
    assert "a2_sz_s42" in text

    rdm = tmp_path / "README.md"
    rdm.write_text("# Demo\n", encoding="utf-8")
    update_readme_results(results, rdm)
    rdm_text = rdm.read_text(encoding="utf-8")
    assert "BEGIN AUTO RESULTS" in rdm_text
    assert "a1_best_s42" in rdm_text

    res = RUNNER.invoke(
        app,
        [
            "report",
            "--results-dir",
            str(results),
            "--out",
            str(tmp_path / "cli_report.md"),
        ],
    )
    assert res.exit_code == 0, res.output
