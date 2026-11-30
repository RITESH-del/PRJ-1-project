"""Unit and integration tests for Phase 1 shared foundation."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from tb_detection.core.data.splits import (
    build_canonical_manifest,
    build_split_file,
)
from tb_detection.core.data.text_inventory import (
    build_text_availability_report,
    extract_montgomery_same_patient_links,
    load_safe_metadata_lookup,
)
from tb_detection.core.eval.harness import RunMetadata, evaluate_run
from tb_detection.core.eval.metrics import save_predictions_csv
from tb_detection.core.tracking.registry import build_results_index
from tb_detection.core.transforms.pipeline import apply_augmentation_pipeline


def _synth_xray(seed: int, size: tuple[int, int] = (96, 96)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.integers(40, 210, size=(12, 12), dtype=np.uint8)
    img = cv2.resize(grid, size, interpolation=cv2.INTER_CUBIC)
    img[20:72, 18:42] = np.clip(img[20:72, 18:42].astype(int) - 35, 15, 255)
    img[20:72, 54:78] = np.clip(img[20:72, 54:78].astype(int) - 35, 15, 255)
    return img.astype(np.uint8)


def _png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_canonical_manifest_and_split_schemes(tmp_path: Path) -> None:
    """Build canonical manifest and test pooled + LOSO splits."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    with ZipFile(raw_dir / "nih.zip", "w") as zf:
        for i in range(1, 5):
            zf.writestr(f"Healthy/{i:08d}_000.png", _png_bytes(_synth_xray(i)))
            zf.writestr(
                f"TB/P{2000 + i}C1X1.png", _png_bytes(_synth_xray(100 + i))
            )
            zf.writestr(
                f"TB/P{2000 + i}C1X2.png", _png_bytes(_synth_xray(200 + i))
            )

    with ZipFile(raw_dir / "shenzen.zip", "w") as zf:
        meta_lines = ["study_id,sex,age,findings"]
        for i in range(1, 5):
            lbl = i % 2
            sid = f"CHNCXR_{i:04d}_{lbl}.png"
            zf.writestr(f"images/{sid}", _png_bytes(_synth_xray(300 + i)))
            meta_lines.append(
                f"{sid},Male,{30 + i},{'STB' if lbl else 'normal'}"
            )
        zf.writestr("shenzhen_metadata.csv", "\n".join(meta_lines))

    with ZipFile(raw_dir / "mont_139.zip", "w") as zf:
        meta_lines = ["study_id,age,gender,findings,findings_tb"]
        # Include explicit same-patient longitudinal link (0113 & 0117)
        entries = [
            ("MCUCXR_0001_0.png", "40", "Female", "normal", "normal"),
            ("MCUCXR_0002_0.png", "50", "Male", "normal", "normal"),
            ("MCUCXR_0113_1.png", "84", "Female", "RML infiltrate TB", "TB"),
            (
                "MCUCXR_0117_1.png",
                "85",
                "Female",
                "stable (same pt as MCUCXR_0113_1)",
                "TB",
            ),
        ]
        for idx, (sid, age, gen, fnd, ftb) in enumerate(entries, start=1):
            zf.writestr(f"images/{sid}", _png_bytes(_synth_xray(400 + idx)))
            meta_lines.append(f'{sid},{age},{gen},"{fnd}",{ftb}')
        zf.writestr("mont_139/montgomery_metadata1.csv", "\n".join(meta_lines))

    out_v2 = tmp_path / "v2"
    manifest_pq = build_canonical_manifest(
        raw_dir, out_v2, target_size=(96, 96)
    )
    assert manifest_pq.is_file()
    assert (out_v2 / "manifest.csv").is_file()
    assert (out_v2 / "dedup_report.csv").is_file()

    # Check text availability & longitudinal links
    links = extract_montgomery_same_patient_links(raw_dir / "mont_139.zip")
    assert "MCUCXR_0113" in links and "MCUCXR_0117" in links["MCUCXR_0113"]
    safe_meta = load_safe_metadata_lookup(raw_dir)
    assert safe_meta["CHNCXR_0001_1.png"]["age"] == "31"
    assert "findings" not in safe_meta["CHNCXR_0001_1.png"]

    text_md = tmp_path / "text_availability.md"
    covs = build_text_availability_report(raw_dir, text_md)
    assert text_md.is_file()
    assert any(c.field == "findings" and c.leaks_label for c in covs)

    # Pooled & LOSO split generation + automatic leakage check
    pooled_ref = build_split_file(
        manifest_pq, scheme="pooled", seed=42, out_dir=out_v2 / "splits"
    )
    loso_ref = build_split_file(
        manifest_pq,
        scheme="loso_shenzhen",
        seed=42,
        out_dir=out_v2 / "splits",
    )
    assert pooled_ref.is_file()
    loso_data = json.loads(loso_ref.read_text(encoding="utf-8"))
    assert loso_data["validator"]["passed"] is True
    assert loso_data["counts"]["test"]["total"] == 4


def test_switchable_augmentation_modes() -> None:
    """Verify none, clahe, scanner, clahe_scanner, and lung mask crop."""
    img = _synth_xray(17, size=(96, 96))
    none_out = apply_augmentation_pipeline(
        img, augmentation_mode="none", is_train=True
    )
    np.testing.assert_array_equal(img, none_out)

    clahe_out = apply_augmentation_pipeline(
        img, augmentation_mode="clahe", is_train=False
    )
    assert clahe_out.shape == img.shape

    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    scan1 = apply_augmentation_pipeline(
        img, augmentation_mode="clahe_scanner", is_train=True, rng=rng1
    )
    scan2 = apply_augmentation_pipeline(
        img, augmentation_mode="clahe_scanner", is_train=True, rng=rng2
    )
    np.testing.assert_array_equal(scan1, scan2)

    cropped = apply_augmentation_pipeline(
        img,
        augmentation_mode="none",
        is_train=False,
        use_lung_mask_crop=True,
    )
    assert cropped.shape == img.shape
    assert (cropped == 0).any()


def test_section14_harness_and_results_index(tmp_path: Path) -> None:
    """Verify evaluate_run produces complete Section 14 artifacts."""
    run_dir = tmp_path / "results" / "a1_pooled" / "a1__test__s42"
    run_dir.mkdir(parents=True)

    save_predictions_csv(
        run_dir / "predictions.csv",
        image_ids=[f"img_{i}" for i in range(12)],
        sources=["shenzhen"] * 6 + ["montgomery"] * 6,
        patient_ids=[f"p_{i}" for i in range(12)],
        split="val",
        labels=[0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1],
        probs_raw=[
            0.1,
            0.2,
            0.3,
            0.8,
            0.9,
            0.7,
            0.15,
            0.25,
            0.35,
            0.75,
            0.85,
            0.95,
        ],
        fold_or_seed=42,
    )
    # Append test rows to the same predictions.csv
    with (run_dir / "predictions.csv").open("a", encoding="utf-8") as handle:
        for i in range(12):
            src = "shenzhen" if i < 6 else "montgomery"
            lbl = 0 if i % 2 == 0 else 1
            pr = 0.2 if lbl == 0 else 0.82
            handle.write(f"test_{i},{src},tp_{i},test,{lbl},{pr},{pr},42\n")

    meta = RunMetadata(
        run_id="a1__test__s42",
        approach="a1",
        model="resnet18",
        pretraining="imagenet",
        augmentation="clahe",
        finetune_depth="full",
        scheme="pooled",
        split_hash="a" * 64,
        seed=42,
        train_sources=("nih", "montgomery"),
        test_sources=("shenzhen", "montgomery"),
        n_bootstrap=30,
    )
    m = evaluate_run(run_dir, meta)
    assert m["schema_version"] == 1
    assert "shenzhen" in m["per_source"]
    assert "montgomery" in m["per_source"]
    assert len(m["overall"]["roc_auc"]["ci95"]) == 2
    assert m["calibration"]["fitted_on"] == "validation"
    assert (run_dir / "curves.json").is_file()
    assert (run_dir / "calibration.json").is_file()
    assert (run_dir / "errors.json").is_file()

    # Recompute check
    m_re = evaluate_run(run_dir, meta, recompute=True)
    assert (
        abs(
            m_re["overall"]["roc_auc"]["value"]
            - m["overall"]["roc_auc"]["value"]
        )
        < 1e-6
    )

    idx = build_results_index(tmp_path / "results")
    assert len(idx["runs"]) == 1
    assert len(idx["errors"]) == 0


def test_gate1_end_to_end_smoke_train_and_eval(tmp_path: Path) -> None:
    """Gate 1 smoke test: 1-epoch tiny model -> predictions -> metrics.json."""
    from torch.utils.data import DataLoader

    from tb_detection.core.train.trainer import (
        TBDataset,
        TrainConfig,
        train_model,
    )

    data_dir = tmp_path / "split_smoke"
    for split, count in (("train", 4), ("val", 3), ("test", 3)):
        for label_idx, label in enumerate(("Normal", "TB")):
            folder = data_dir / split / label
            folder.mkdir(parents=True)
            for i in range(count):
                fname = f"CHNCXR_{split}_{label_idx}_{i}_{label_idx}.png"
                cv2.imwrite(
                    str(folder / fname),
                    _synth_xray(1000 + label_idx * 50 + i, size=(64, 64)),
                )

    run_dir = tmp_path / "results" / "a1_pooled" / "a1__resnet18__smoke__s42"
    run_dir.mkdir(parents=True)

    cfg = TrainConfig(
        data_dir=data_dir,
        output_dir=run_dir / "checkpoints",
        model_name="resnet18",
        epochs=1,
        batch_size=4,
        device="cpu",
        num_workers=0,
        seed=42,
        target_size=(64, 64),
        transform_mode="imagenet_rgb",
        monitor_metric="val_auc",
    )
    model, _ = train_model(cfg)
    model.eval()

    all_rows: list[dict[str, object]] = []
    for sp in ("val", "test"):
        ds = TBDataset(
            data_dir,
            split=sp,
            augment=False,
            target_size=(64, 64),
            transform_mode="imagenet_rgb",
        )
        loader = DataLoader(ds, batch_size=4, shuffle=False)
        all_rows.extend(_collect_rows_for_smoke(model, loader, sp))

    import csv
    from tb_detection.core.eval.metrics import PREDICTIONS_CSV_COLUMNS

    with (run_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(PREDICTIONS_CSV_COLUMNS)
        )
        writer.writeheader()
        writer.writerows(all_rows)

    meta = RunMetadata(
        run_id="a1__resnet18__smoke__s42",
        approach="a1",
        model="resnet18",
        pretraining="imagenet",
        augmentation="none",
        finetune_depth="full",
        scheme="pooled",
        split_hash="0" * 64,
        seed=42,
        train_sources=("shenzhen",),
        test_sources=("shenzhen",),
        n_bootstrap=20,
    )
    metrics = evaluate_run(run_dir, meta)
    assert metrics["schema_version"] == 1
    assert (run_dir / "metrics.json").is_file()
    idx = build_results_index(tmp_path / "results")
    assert len(idx["runs"]) == 1
    assert len(idx["errors"]) == 0


def _collect_rows_for_smoke(
    model: object, loader: object, split_name: str
) -> list[dict[str, object]]:
    import torch

    rows: list[dict[str, object]] = []
    model.eval()  # type: ignore[attr-defined]
    with torch.no_grad():
        for images, labels, paths in loader:  # type: ignore[attr-defined]
            out = model(pixel_values=images)  # type: ignore[operator]
            probs = torch.softmax(out.logits, dim=1)[:, 1].cpu().numpy()
            for p, lbl, path in zip(probs, labels.numpy(), paths):
                rows.append(
                    {
                        "image_id": Path(path).stem,
                        "source": "shenzhen",
                        "patient_id": Path(path).stem,
                        "split": split_name,
                        "label": int(lbl),
                        "prob_raw": f"{float(p):.8f}",
                        "prob_calibrated": f"{float(p):.8f}",
                        "fold_or_seed": 42,
                    }
                )
    return rows
