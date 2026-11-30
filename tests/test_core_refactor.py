"""Regression and unit tests for Phase 0 refactored core modules."""

from __future__ import annotations

import csv
import json
import logging
import types
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from tb_detection.cli import app as tb_app
from tb_detection.core.config import load_model_config
from tb_detection.core.data.dedup import (
    cluster_near_duplicates,
    compute_dhash,
    compute_image_signature,
    compute_phash,
    find_cross_split_duplicates,
    write_dedup_report,
)
from tb_detection.core.data.make_dataset import (
    DatasetConfig,
    _patient_id,
    _patient_namespace,
    build_dataset,
)
from tb_detection.core.data.manifest import (
    compute_manifest_hash,
    load_manifest_rows,
    log_source_class_balance,
    write_manifest_csv,
)
from tb_detection.core.data.patient import (
    anonymize_patient_id,
    build_patient_key,
    parse_patient_id,
    resolve_patient_namespace,
)
from tb_detection.core.data.validate import validate_dataset
from tb_detection.core.eval.biostatistics import (
    DataLeakageError,
    TemperatureScaler,
    compute_patient_bootstrap_ci,
)
from tb_detection.core.eval.hospitals import search_optimal_threshold
from tb_detection.core.eval.metrics import (
    compute_metrics,
    recompute_metrics_from_predictions,
    save_predictions_csv,
)
from tb_detection.core.eval.thresholds import (
    find_clinical_operating_threshold,
    select_validation_thresholds,
)
from tb_detection.core.models.registry import (
    TorchXRayVisionClassifier,
    build_model,
)
from tb_detection.core.tracking.queue import JobQueue
from tb_detection.core.tracking.registry import (
    build_results_index,
    ensure_run_dir,
    make_run_id,
)
from tb_detection.core.train.seeding import (
    compute_split_hash,
    seed_worker,
    set_deterministic_seed,
)
from tb_detection.core.train.trainer import (
    TBDataset,
    TrainConfig,
    _setup_optimizer,
    train_model,
)
from tb_detection.core.transforms.cache import TransformCache
from tb_detection.core.transforms.pipeline import (
    LEGACY_TRAIN_MEAN,
    LEGACY_TRAIN_STD,
    apply_transform_mode,
    get_default_target_size,
    get_normalization_stats,
    normalize_xray,
)


def _textured_xray(seed: int, size: tuple[int, int] = (96, 96)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.integers(30, 220, size=(12, 12), dtype=np.uint8)
    img = cv2.resize(grid, size, interpolation=cv2.INTER_CUBIC)
    img[20:70, 20:42] = np.clip(img[20:70, 20:42].astype(int) - 40, 10, 255)
    img[20:70, 54:76] = np.clip(img[20:70, 54:76].astype(int) - 40, 10, 255)
    return img.astype(np.uint8)


def _encode_png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()


def test_belarus_patient_id_and_namespace_grouping() -> None:
    """Regression: Belarus P<id>C<case>X<xray> must group under belarus:P*."""
    assert parse_patient_id("P10193C1X2.png") == "P10193"
    assert parse_patient_id("P10193C1X3.png") == "P10193"
    assert parse_patient_id("P10193C2X1.png") == "P10193"
    assert _patient_id("P10548C3X2.png") == "P10548"
    assert _patient_id("00000023_000.png") == "00000023"

    nih_arc = Path("nih.zip")
    assert _patient_namespace("P10193C1X2.png", nih_arc) == "belarus"
    assert _patient_namespace("00000023_000.png", nih_arc) == "nih"
    assert resolve_patient_namespace("CHNCXR_0001_0.png", nih_arc) == (
        "shenzhen"
    )
    assert resolve_patient_namespace("MCUCXR_0001_0.png", nih_arc) == (
        "montgomery"
    )
    assert build_patient_key("P10193C1X2.png", nih_arc) == "belarus:P10193"
    assert build_patient_key("00000023_000.png", nih_arc) == "nih:00000023"


def test_belarus_multi_exam_no_cross_split_leakage(tmp_path: Path) -> None:
    """Regression: multi-exam Belarus patients stay together across splits."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    raw_dir.mkdir()

    with ZipFile(raw_dir / "nih.zip", "w") as zf:
        for idx in range(1, 7):
            img_n = _textured_xray(idx)
            zf.writestr(
                f"Healthy/{idx:08d}_000.png",
                _encode_png(img_n),
            )
            for exam_idx, case_no in enumerate((1, 2, 3), start=1):
                img_t = _textured_xray(100 + idx * 10 + exam_idx)
                zf.writestr(
                    f"TB/P{10000 + idx}C{case_no}X{exam_idx}.png",
                    _encode_png(img_t),
                )

    cfg = DatasetConfig(
        raw_dir=raw_dir,
        processed_dir=out_dir,
        target_size=(96, 96),
        write_parquet=True,
        write_dedup_csv=True,
    )
    build_dataset(raw_dir, out_dir, seed=42, config=cfg)

    rows = load_manifest_rows(out_dir / "manifest.csv")
    assert len(rows) == 24
    assert (out_dir / "manifest.parquet").is_file()
    parquet_rows = load_manifest_rows(out_dir / "manifest.parquet")
    assert len(parquet_rows) == 24

    belarus_splits: dict[str, set[str]] = {}
    for row in rows:
        assert row["hospital"] in {"nih", "belarus"}
        if row["hospital"] == "belarus":
            belarus_splits.setdefault(row["patient_id"], set()).add(
                row["split"]
            )
    assert all(len(s) == 1 for s in belarus_splits.values())

    res = validate_dataset(processed_dir=out_dir, report_path=None)
    assert res.is_valid is True
    assert res.patient_leaks == {}


def test_validator_rejects_leaked_belarus_and_anonymizes_report(
    tmp_path: Path,
) -> None:
    """Regression: validator catches legacy P*C*X* cross-split leaks."""
    root = tmp_path / "leaked_belarus"
    rows = []
    for split, fname, pid in (
        ("train", "train/TB/P10193C1X2.png", "P10193C1X2"),
        ("val", "val/TB/P10193C1X3.png", "P10193C1X3"),
        ("test", "test/Normal/00000001_000.png", "00000001"),
    ):
        p = root / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), _textured_xray(len(rows) + 1))
        rows.append(
            {
                "filename": fname,
                "label": "TB" if "TB" in fname else "Normal",
                "split": split,
                "patient_id": pid,
                "source": "nih",
                "hospital": "belarus" if pid.startswith("P") else "nih",
            }
        )
    write_manifest_csv(root / "manifest.csv", rows)

    report = tmp_path / "val_report.txt"
    res = validate_dataset(processed_dir=root, report_path=report)
    assert res.is_valid is False
    assert "P10193" in res.patient_leaks
    report_text = report.read_text(encoding="utf-8")
    assert "P10193" not in report_text
    assert anonymize_patient_id("P10193") in report_text


def test_validator_and_cli_fail_on_phash_cross_split_duplicate(
    tmp_path: Path,
) -> None:
    """Regression: near-duplicate images across splits fail validation."""
    root = tmp_path / "phash_leak"
    base_img = _textured_xray(777, size=(128, 128))
    near_dup = np.clip(base_img.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    other_img = _textured_xray(888, size=(128, 128))

    rows = []
    for split, pid, img in (
        ("train", "P001", base_img),
        ("test", "P002", near_dup),
        ("val", "P003", other_img),
    ):
        fname = f"{split}/TB/{pid}.png"
        p = root / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
        rows.append(
            {
                "filename": fname,
                "label": "TB",
                "split": split,
                "patient_id": pid,
                "source": "fixture",
                "hospital": "fixture",
            }
        )
    write_manifest_csv(root / "manifest.csv", rows)

    res = validate_dataset(processed_dir=root, report_path=None)
    assert res.is_valid is False
    assert len(res.phash_leaks) == 1

    runner = CliRunner()
    cli_res = runner.invoke(tb_app, ["data", "validate", "--split", str(root)])
    assert cli_res.exit_code == 1


def test_dedup_utilities_and_manifest_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    img_a = _textured_xray(11, size=(128, 128))
    img_b = cv2.GaussianBlur(img_a, (3, 3), 0.5)
    p1 = tmp_path / "train" / "a.png"
    p2 = tmp_path / "test" / "b.png"
    p1.parent.mkdir(parents=True)
    p2.parent.mkdir(parents=True)
    cv2.imwrite(str(p1), img_a)
    cv2.imwrite(str(p2), img_b)

    assert compute_phash(img_a) == compute_phash(img_a)
    assert compute_dhash(img_a) == compute_dhash(img_a)
    s1 = compute_image_signature(
        p1, image_id="a", filename="a.png", split="train", patient_id="p1"
    )
    s2 = compute_image_signature(
        p2, image_id="b", filename="b.png", split="test", patient_id="p2"
    )
    assert s1 is not None and s2 is not None
    clusters = cluster_near_duplicates(
        [s1, s2], max_phash_dist=6, max_dhash_dist=6
    )
    assert len(clusters) == 1
    assert find_cross_split_duplicates(
        [s1, s2], max_phash_dist=6, max_dhash_dist=6
    )
    report_csv = write_dedup_report(clusters, tmp_path / "dedup_report.csv")
    assert report_csv.is_file()

    rows = [
        {
            "filename": "a.png",
            "split": "train",
            "label": "TB",
            "hospital": "nih",
        },
        {
            "filename": "b.png",
            "split": "test",
            "label": "Normal",
            "hospital": "shenzhen",
        },
    ]
    assert len(compute_manifest_hash(rows)) == 64
    with caplog.at_level(logging.INFO):
        summary = log_source_class_balance(rows)
    assert summary["train"]["nih"]["TB"] == 1
    assert "per-source balance" in caplog.text


def test_versioned_transform_modes_and_cache(tmp_path: Path) -> None:
    """Verify otsu_oct15 vs otsu_nov21, imagenet_rgb, xrv_standard, cache."""
    img = _textured_xray(42, size=(128, 128))
    out_oct15 = apply_transform_mode(img, transform_mode="otsu_oct15")
    out_nov21 = apply_transform_mode(img, transform_mode="otsu_nov21")
    out_lseg = apply_transform_mode(img, transform_mode="lung_seg_v1")
    out_inet = apply_transform_mode(img, transform_mode="imagenet_rgb")
    out_xrv = apply_transform_mode(img, transform_mode="xrv_standard")

    assert out_oct15.shape == (3, 128, 128)
    assert out_nov21.shape == (3, 128, 128)
    assert out_lseg.shape == (3, 128, 128)
    assert out_inet.shape == (3, 128, 128)
    assert out_xrv.shape == (1, 128, 128)
    assert out_xrv.min() >= -1024.0 and out_xrv.max() <= 1024.0

    # Oct 15 ch1 leaves masked background at normalize_xray(0) (~ -2.3676),
    # whereas Nov 21 sets masked background pixels to 0.0.
    bg_norm = float(normalize_xray(np.zeros((1, 1), dtype=np.uint8))[0, 0])
    expected_bg = -LEGACY_TRAIN_MEAN / LEGACY_TRAIN_STD
    assert np.isclose(bg_norm, expected_bg, atol=1e-4)
    assert not np.allclose(out_oct15[1], out_nov21[1])
    assert (out_nov21[1] == 0.0).any()

    assert get_default_target_size("facebook/dinov2-small") == (518, 518)
    assert get_default_target_size("convnext_tiny") == (224, 224)
    stats = get_normalization_stats("convnext_tiny", "imagenet_rgb")
    assert stats["channels"] == 3

    img_file = tmp_path / "x.png"
    cv2.imwrite(str(img_file), img)
    cache = TransformCache(
        tmp_path / "cache", transform_mode="otsu_nov21", target_size=(128, 128)
    )
    arr1 = cache.get_or_compute(img_file, lambda: out_nov21)
    arr2 = cache.get_or_compute(
        img_file, lambda: (_ for _ in ()).throw(AssertionError("cache miss"))
    )
    np.testing.assert_allclose(arr1, arr2)


def test_validation_only_thresholds_metrics_and_bootstrap(
    tmp_path: Path,
) -> None:
    """Enforce zero test-set threshold/calibration tuning & full metrics."""
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.35, 0.7, 0.8, 0.9, 0.4, 0.65])
    pids = ["p1", "p1", "p2", "p3", "p3", "p4", "p5", "p6"]

    with pytest.raises(DataLeakageError):
        find_clinical_operating_threshold(y_true, y_prob, split_name="test")
    with pytest.raises(DataLeakageError):
        search_optimal_threshold(y_true, y_prob, split_name="test")
    with pytest.raises(DataLeakageError):
        TemperatureScaler().fit(y_true, y_prob, split_name="test")

    val_taus = select_validation_thresholds(y_true, y_prob, split_name="val")
    assert "youden" in val_taus and "sens95" in val_taus

    scaler = TemperatureScaler()
    temp = scaler.fit(y_true, y_prob, split_name="val")
    assert temp > 0.0
    cal_probs = scaler.transform(y_prob)
    assert cal_probs.shape == y_prob.shape

    m = compute_metrics(
        y_true,
        (y_prob >= 0.5).astype(int),
        y_prob,
        locked_thresholds=val_taus,
    )
    for key in ("balanced_accuracy", "pr_auc", "mcc", "roc_auc"):
        assert key in m
    assert "youden" in m["clinical_operating_points"]

    pred_csv = save_predictions_csv(
        tmp_path / "predictions.csv",
        image_ids=[f"img_{i}.png" for i in range(len(y_true))],
        sources=["shenzhen"] * len(y_true),
        patient_ids=pids,
        split="test",
        labels=y_true.tolist(),
        probs_raw=y_prob.tolist(),
        probs_calibrated=y_prob.tolist(),
        fold_or_seed=42,
    )
    recomputed = recompute_metrics_from_predictions(pred_csv)
    assert abs(recomputed["roc_auc"] - m["roc_auc"]) < 1e-6
    assert abs(recomputed["mcc"] - m["mcc"]) < 1e-6

    ci = compute_patient_bootstrap_ci(
        y_true,
        y_prob,
        pids,
        lambda yt, ys: float(np.mean((ys >= 0.5).astype(int) == yt)),
        n_bootstrap=50,
        seed=42,
    )
    assert 0.0 <= ci.ci_lower <= ci.estimate <= ci.ci_upper <= 1.0


def test_deterministic_seeding_resume_and_layer_decay(
    tmp_path: Path,
) -> None:
    """Verify deterministic TBDataset, layer decay, warmup, and resume."""
    data_dir = tmp_path / "data"
    for split in ("train", "val"):
        for label_idx, label in enumerate(("Normal", "TB")):
            folder = data_dir / split / label
            folder.mkdir(parents=True)
            for i in range(4):
                cv2.imwrite(
                    str(folder / f"CHNCXR_{label_idx}{i:03d}_{label_idx}.png"),
                    _textured_xray(label_idx * 50 + i, size=(64, 64)),
                )

    set_deterministic_seed(42, deterministic=True)
    seed_worker(0)
    ds1 = TBDataset(
        data_dir,
        split="train",
        augment=True,
        target_size=(64, 64),
        transform_mode="imagenet_rgb",
        seed=42,
    )
    ds2 = TBDataset(
        data_dir,
        split="train",
        augment=True,
        target_size=(64, 64),
        transform_mode="imagenet_rgb",
        seed=42,
    )
    x1, _, _ = ds1[0]
    x2, _, _ = ds2[0]
    torch.testing.assert_close(x1, x2)
    shash = compute_split_hash([("a.png", "train"), ("b.png", "val")])
    assert len(shash) == 64

    dino = build_model(
        "facebook/dinov2-small", freeze_backbone=False, train_top_k=3
    )
    opt = _setup_optimizer(
        dino,
        TrainConfig(
            learning_rate=1e-3,
            backbone_lr=1e-4,
            layer_decay=0.75,
            train_top_k=3,
        ),
    )
    assert len(opt.param_groups) > 2

    out_dir = tmp_path / "run_out"
    cfg1 = TrainConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        model_name="resnet18",
        epochs=1,
        batch_size=4,
        device="cpu",
        num_workers=0,
        seed=42,
        target_size=(64, 64),
        transform_mode="imagenet_rgb",
        monitor_metric="val_auc",
        warmup_ratio=0.1,
    )
    _, hist1 = train_model(cfg1)
    assert len(hist1["val_auc"]) == 1
    assert (out_dir / "config.resolved.toml").is_file()
    assert (out_dir / "env.json").is_file()
    assert (out_dir / "status.json").is_file()
    assert (out_dir / "last_checkpoint.pt").is_file()

    cfg2 = TrainConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        model_name="resnet18",
        epochs=2,
        batch_size=4,
        device="cpu",
        num_workers=0,
        seed=42,
        target_size=(64, 64),
        transform_mode="imagenet_rgb",
        monitor_metric="val_auc",
        resume_from=out_dir / "last_checkpoint.pt",
    )
    _, hist2 = train_model(cfg2)
    assert len(hist2["val_auc"]) == 2


def test_tracking_queue_xrv_and_no_module_shadowing(tmp_path: Path) -> None:
    """Verify queue locks, results_index, XRV wrapper, and shim integrity."""
    import tb_detection_model.models as m
    import tb_detection_model.models.train_model as tm

    assert hasattr(tm, "train_model")
    assert callable(tm.train_model)
    assert isinstance(m.train_model, types.ModuleType)
    assert m.train_model is tm

    xrv_model = TorchXRayVisionClassifier(
        pretrained=False, freeze_backbone=True
    )
    x_in = torch.randn(2, 1, 224, 224)
    out = xrv_model(pixel_values=x_in)
    assert out.logits.shape == (2, 2)
    xrv_model.save_pretrained(tmp_path / "xrv_saved")
    assert (tmp_path / "xrv_saved" / "config.json").is_file()

    queue = JobQueue(queue_dir=tmp_path / "queue", max_concurrent=1)
    j1 = queue.submit(["tb", "train"])
    j2 = queue.submit(["tb", "train"])
    lock1 = queue.acquire_slot(j1.job_id)
    assert lock1 is not None
    assert queue.acquire_slot(j2.job_id, timeout_seconds=0.05) is None
    queue.release_slot(lock1, j1.job_id)
    lock2 = queue.acquire_slot(j2.job_id)
    assert lock2 is not None
    assert queue.cancel(j2.job_id) is True

    results_root = tmp_path / "results"
    rid = make_run_id(
        approach="a1",
        model="resnet18",
        pretraining="imagenet",
        augmentation="none",
        depth="full",
        split_scheme="pooled",
        seed=42,
    )
    rdir = ensure_run_dir(results_root, "a1_pooled", rid)
    (rdir / "metrics.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": rid,
                "approach": "a1",
                "model": "resnet18",
                "split": {
                    "scheme": "pooled",
                    "split_hash": "0" * 64,
                    "seed": 42,
                    "leakage_check": {
                        "patient_overlap": 0,
                        "duplicate_overlap": 0,
                        "passed": True,
                    },
                },
                "test_sources": ["shenzhen"],
                "train_sources": ["nih", "montgomery"],
                "threshold": {
                    "youden": 0.5,
                    "sens95": 0.4,
                    "selected_on": "validation",
                    "used": "youden",
                },
                "overall": {
                    "accuracy": {"value": 0.9, "ci95": [0.8, 0.98]},
                    "roc_auc": {"value": 0.95, "ci95": [0.88, 0.99]},
                },
                "per_source": {
                    "shenzhen": {
                        "accuracy": {"value": 0.9, "ci95": [0.8, 0.98]}
                    }
                },
                "calibration": {
                    "ece_before": 0.05,
                    "ece_after": 0.03,
                    "brier_before": 0.1,
                    "brier_after": 0.08,
                    "temperature": 1.0,
                    "fitted_on": "validation",
                },
                "threshold_drift": {
                    "val_sensitivity": 0.9,
                    "val_specificity": 0.9,
                    "test_sensitivity": 0.88,
                    "test_specificity": 0.91,
                },
                "flags": {
                    "contaminated_sources": [],
                    "reproduction_status": "original",
                    "timeout": False,
                    "low_confidence_grouping": False,
                },
                "provenance": {
                    "git_commit": "abc",
                    "config_hash": "def",
                    "created_utc": "2026-12-01T00:00:00Z",
                    "command": "tb train",
                },
            }
        ),
        encoding="utf-8",
    )
    bad_dir = results_root / "a1_pooled" / "bad_run"
    bad_dir.mkdir(parents=True)
    (bad_dir / "metrics.json").write_text('{"bad": true}', encoding="utf-8")

    idx = build_results_index(results_root)
    assert len(idx["runs"]) == 1
    assert len(idx["errors"]) == 1

    cfg = load_model_config(Path("configs/base.toml"))
    assert cfg.target_size == (518, 518)
    assert cfg.transform_mode == "otsu_nov21"
    with pytest.raises(Exception):
        with open(tmp_path / "none.csv", "w") as f:
            csv.writer(f).writerow(["a"])
        recompute_metrics_from_predictions(tmp_path / "none.csv")


def test_tb_cli_commands(tmp_path: Path) -> None:
    """Smoke-test unified ``tb`` CLI subcommands."""
    runner = CliRunner()
    qdir = tmp_path / "q"
    sub = runner.invoke(
        tb_app, ["queue", "submit", "--queue-dir", str(qdir), "echo", "ok"]
    )
    assert sub.exit_code == 0
    jid = json.loads(sub.output)["job_id"]
    st = runner.invoke(tb_app, ["queue", "status", "--queue-dir", str(qdir)])
    assert st.exit_code == 0
    assert jid in st.output
    cn = runner.invoke(
        tb_app, ["queue", "cancel", jid, "--queue-dir", str(qdir)]
    )
    assert cn.exit_code == 0

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    save_predictions_csv(
        run_dir / "predictions.csv",
        image_ids=["a.png", "b.png"],
        sources=["shenzhen", "shenzhen"],
        patient_ids=["CHNCXR_0001", "CHNCXR_0002"],
        split="test",
        labels=[0, 1],
        probs_raw=[0.1, 0.9],
    )
    ev = runner.invoke(tb_app, ["eval", "--run", str(run_dir), "--recompute"])
    assert ev.exit_code == 0
    assert '"roc_auc": 1.0' in ev.output

    res_dir = tmp_path / "res"
    res_dir.mkdir()
    db = runner.invoke(
        tb_app, ["dashboard", "build", "--results-dir", str(res_dir)]
    )
    assert db.exit_code == 0
    rep = runner.invoke(
        tb_app,
        [
            "report",
            "--results-dir",
            str(res_dir),
            "--out",
            str(tmp_path / "final_report.md"),
        ],
    )
    assert rep.exit_code == 0
    assert (tmp_path / "final_report.md").is_file()
