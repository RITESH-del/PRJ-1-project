"""Acceptance tests for Phase 1b static dashboard on mock data."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from tb_detection.cli import app as tb_app
from tb_detection.core.eval.harness import RunMetadata, evaluate_run
from tb_detection.core.eval.metrics import save_predictions_csv


def test_dashboard_build_mock_five_approaches_and_malformed_rejection(
    tmp_path: Path,
) -> None:
    """Verify dashboard builds from mock results across a1..a5."""
    results_dir = tmp_path / "results"
    for app_id, scheme in (
        ("a1", "pooled"),
        ("a2", "loso_shenzhen"),
        ("a3", "loso_montgomery"),
        ("a4", "pooled"),
        ("a5", "pooled"),
    ):
        rid = f"{app_id}__mock__s42"
        rdir = results_dir / app_id / rid
        rdir.mkdir(parents=True)
        save_predictions_csv(
            rdir / "predictions.csv",
            image_ids=[f"v_{i}" for i in range(8)],
            sources=["shenzhen"] * 4 + ["montgomery"] * 4,
            patient_ids=[f"pv_{i}" for i in range(8)],
            split="val",
            labels=[0, 0, 1, 1, 0, 0, 1, 1],
            probs_raw=[0.1, 0.2, 0.85, 0.9, 0.15, 0.25, 0.8, 0.88],
            fold_or_seed=42,
        )
        with (rdir / "predictions.csv").open("a", encoding="utf-8") as handle:
            for i in range(8):
                src = "shenzhen" if i < 4 else "montgomery"
                lbl = 0 if i % 2 == 0 else 1
                pr = 0.2 if lbl == 0 else 0.84
                handle.write(f"t_{i},{src},pt_{i},test,{lbl},{pr},{pr},42\n")
        meta = RunMetadata(
            run_id=rid,
            approach=app_id,
            model="dinov2-small",
            pretraining="selfsup",
            augmentation="clahe",
            finetune_depth="last2",
            scheme=scheme,
            split_hash="0" * 64,
            seed=42,
            train_sources=("nih", "montgomery"),
            test_sources=("shenzhen", "montgomery"),
            n_bootstrap=20,
        )
        evaluate_run(rdir, meta)

    # Add a malformed run to confirm rejection with visible error
    bad_dir = results_dir / "a1" / "malformed_run"
    bad_dir.mkdir(parents=True)
    (bad_dir / "metrics.json").write_text(
        '{"incomplete": 1}', encoding="utf-8"
    )

    export_html = tmp_path / "dashboard_export.html"
    runner = CliRunner()
    res = runner.invoke(
        tb_app,
        [
            "dashboard",
            "build",
            "--results-dir",
            str(results_dir),
            "--dashboard-dir",
            "dashboard",
            "--export-html",
            str(export_html),
        ],
    )
    assert res.exit_code == 0
    assert "5 valid run(s), 1 error(s)" in res.output

    idx = json.loads(
        (results_dir / "results_index.json").read_text(encoding="utf-8")
    )
    assert len(idx["runs"]) == 5
    assert len(idx["errors"]) == 1
    assert export_html.is_file()
    html_text = export_html.read_text(encoding="utf-8")
    assert "RESEARCH USE ONLY" in html_text
    assert "a1__mock__s42" in html_text
    assert "malformed_run" in html_text
