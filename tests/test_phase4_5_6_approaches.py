"""Tests for Approach 3 (foundation), 4 (privileged text), and 5 (ensemble)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from tb_detection.approaches.a3_foundation.suite import (
    A3_FOUNDATION_MODELS,
    compute_umap_analysis,
    generate_a3_configs,
    run_linear_probe,
)
from tb_detection.approaches.a4_privileged.suite import (
    build_clinical_text,
    predict_image_only,
)
from tb_detection.approaches.a5_ensemble.suite import (
    compute_pairwise_diversity,
    greedy_forward_select,
    run_embedding_gbdt_ensemble,
    run_prediction_ensemble,
)
from tb_detection.cli import app
from tb_detection.core.eval.metrics import PREDICTIONS_CSV_COLUMNS
from tb_detection.core.models.registry import build_model

RUNNER = CliRunner()


def _make_mock_manifest_and_cache(tmp_path: Path) -> tuple[Path, Path]:
    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    rng = np.random.default_rng(42)
    embs = []
    iids = []
    labels = []
    sources = []
    pids = []

    for sp, count in (("train", 30), ("val", 12), ("test", 12)):
        for i in range(count):
            y = i % 2
            lbl = "TB" if y == 1 else "Normal"
            src = "shenzhen" if i % 2 == 0 else "nih"
            iid = f"{sp}_{i:02d}"
            pid = f"pt_{iid}"
            rel_p = f"{sp}/{lbl}/{iid}.png"
            img_disk = proc / rel_p
            img_disk.parent.mkdir(parents=True, exist_ok=True)
            img_disk.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
            rows.append(
                {
                    "filename": rel_p,
                    "image_id": iid,
                    "label": lbl,
                    "split": sp,
                    "patient_id": pid,
                    "split_group": pid,
                    "source": src,
                    "hospital": src,
                }
            )
            vec = rng.normal(loc=1.5 if y == 1 else -1.5, scale=0.6, size=16)
            vec = vec / np.linalg.norm(vec)
            embs.append(vec.astype(np.float32))
            iids.append(iid)
            labels.append(y)
            sources.append(src)
            pids.append(pid)

    man_p = proc / "manifest.csv"
    with man_p.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sp_p = tmp_path / "split_ref.json"
    sp_p.write_text(
        json.dumps(
            {
                "scheme": "pooled",
                "seed": 42,
                "split_hash": "abc123",
                "processed_dir": str(proc),
                "manifest_path": str(man_p),
                "validator": {"passed": True},
            }
        ),
        encoding="utf-8",
    )

    cache_p = tmp_path / "cache" / "mock_model.npz"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_p,
        embeddings=np.stack(embs, axis=0),
        image_id=np.array(iids),
        label=np.array(labels, dtype=np.int64),
        source=np.array(sources),
        patient_id=np.array(pids),
    )
    return sp_p, cache_p


def test_a3_contamination_linear_probe_and_umap(tmp_path: Path) -> None:
    xrv_all = [s for s in A3_FOUNDATION_MODELS if s.tag == "xrv_all"][0]
    assert "nih" in xrv_all.contaminated_sources
    cfgs = generate_a3_configs(tmp_path / "configs")
    assert len(cfgs) >= 20

    sp_p, cache_p = _make_mock_manifest_and_cache(tmp_path)
    results_dir = tmp_path / "results"
    metrics = run_linear_probe(
        xrv_all,
        sp_p,
        cache_p,
        results_dir,
        run_id="a3_mock_lp_s42",
    )
    assert metrics["flags"]["contaminated_sources"] == ["nih"]
    assert metrics["overall"]["roc_auc"]["value"] > 0.8

    umap_res = compute_umap_analysis(
        cache_p.parent, tmp_path / "umap.json", max_points=50
    )
    assert "mock_model" in umap_res
    assert "silhouette_disease" in umap_res["mock_model"]


def test_a4_clinical_text_non_leaking_and_image_only_inference() -> None:
    txt = build_clinical_text(
        {"age": "45", "sex": "Male"}, field_subset="age_sex"
    )
    assert "45 year old male" in txt
    assert "tb" not in txt.lower()
    assert "normal" not in txt.lower()

    with pytest.raises(ValueError, match="Label-leaking"):
        build_clinical_text(
            {"age": "30", "sex": "tb"}, field_subset="sex_only"
        )

    model = build_model("resnet18", num_labels=2, pretrained=False)
    probs = predict_image_only(model, torch.zeros(2, 3, 64, 64))
    assert probs.shape == (2,)
    assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0


def _write_member_preds(
    member_dir: Path, split_ref_path: Path, shift: float
) -> None:
    member_dir.mkdir(parents=True, exist_ok=True)
    sp = json.loads(split_ref_path.read_text(encoding="utf-8"))
    with Path(sp["manifest_path"]).open("r", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    rng = np.random.default_rng(int(shift * 100))
    out = []
    for r in rows:
        if r["split"] not in ("val", "test"):
            continue
        y = 1 if r["label"] == "TB" else 0
        p = float(
            np.clip(0.75 if y == 1 else 0.25 + rng.normal(0, 0.08), 0.02, 0.98)
        )
        out.append(
            {
                "image_id": r["image_id"],
                "source": r["source"],
                "patient_id": r["patient_id"],
                "split": r["split"],
                "label": y,
                "prob_raw": f"{p:.6f}",
                "prob_calibrated": f"{p:.6f}",
                "fold_or_seed": 42,
            }
        )
    with (member_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as h:
        w = csv.DictWriter(h, fieldnames=list(PREDICTIONS_CSV_COLUMNS))
        w.writeheader()
        w.writerows(out)


def test_a5_ensembles_e1_to_e5_and_cli(tmp_path: Path) -> None:
    sp_p, cache_p = _make_mock_manifest_and_cache(tmp_path)
    results_dir = tmp_path / "results"
    m1, m2, m3 = (
        tmp_path / "m1",
        tmp_path / "m2",
        tmp_path / "m3",
    )
    _write_member_preds(m1, sp_p, 1.0)
    _write_member_preds(m2, sp_p, 2.0)
    _write_member_preds(m3, sp_p, 3.0)

    sel = greedy_forward_select(
        np.array([[0.1, 0.2], [0.9, 0.8], [0.2, 0.3], [0.8, 0.7]]),
        np.array([0, 1, 0, 1]),
    )
    assert len(sel) >= 1
    div = compute_pairwise_diversity(
        ["m1", "m2"], np.array([[0.1, 0.9], [0.8, 0.2]])
    )
    assert div["pairs"][0]["disagreement_rate"] == 1.0

    for comb in (
        "E1_simple_avg",
        "E2_weighted_avg",
        "E3_rank_avg",
        "E4_stacking",
    ):
        metrics = run_prediction_ensemble(
            f"ens_{comb}", comb, [m1, m2, m3], sp_p, results_dir
        )
        assert metrics["overall"]["roc_auc"]["value"] >= 0.5
        assert (
            results_dir / "a5_ensemble" / f"ens_{comb}" / "diversity.json"
        ).is_file()

    m_gbdt = run_embedding_gbdt_ensemble(
        "ens_E5", [cache_p], sp_p, results_dir
    )
    assert m_gbdt["overall"]["roc_auc"]["value"] >= 0.5

    toml_p = tmp_path / "ens.toml"
    toml_p.write_text(
        "\n".join(
            [
                "[ensemble]",
                'run_id = "ens_cli_s42"',
                'combiner = "E2_weighted_avg"',
                f'split_ref_path = "{sp_p}"',
                f'results_root = "{results_dir}"',
                f'member_dirs = ["{m1}", "{m2}"]',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = RUNNER.invoke(app, ["ensemble", "--config", str(toml_p)])
    assert res.exit_code == 0, res.output
