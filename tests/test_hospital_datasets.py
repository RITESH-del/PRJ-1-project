"""Tests for hospital dataset generation, patient isolation, and manifests.

Verifies:
1. Hospital dataset generation integrity: NIH, Shenzhen, and Montgomery.
2. Zero patient leakage across train/val/test splits within each hospital.
3. Correct manifest fields (filename, label, split, patient_id, hospital).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from tb_detection_model.cli import app
from tb_detection_model.data.make_dataset import (
    HOSPITAL_MANIFEST_FIELDS,
    DatasetConfig,
    build_dataset,
    build_hospital_datasets,
)
from tb_detection_model.data.validate_processed import validate_dataset

runner = CliRunner()


def _synthetic_png_bytes(
    base_intensity: int, delta: int = 25, variant: int = 0
) -> bytes:
    """Generate distinct synthetic chest X-ray image bytes."""
    rng = np.random.default_rng(variant + 1000)
    grid = rng.integers(
        max(10, base_intensity - 40),
        min(250, base_intensity + 40),
        size=(8, 10),
        dtype=np.uint8,
    )
    img = cv2.resize(grid, (100, 80), interpolation=cv2.INTER_CUBIC)
    success, encoded = cv2.imencode(".png", img)
    assert success
    return encoded.tobytes()


def _create_hospital_archive(
    archive_path: Path,
    hospital: str,
    patient_count: int = 6,
    images_per_patient: int = 1,
) -> None:
    """Create a temporary synthetic ZIP archive for a specified hospital."""
    with ZipFile(archive_path, "w") as archive:
        for idx in range(1, patient_count + 1):
            label = "TB" if idx % 2 == 1 else "Normal"
            suffix = "1" if label == "TB" else "0"

            if hospital == "nih":
                patient_str = f"{idx:08d}"
            elif hospital == "shenzhen":
                patient_str = f"CHNCXR_{idx:04d}"
            elif hospital == "montgomery":
                patient_str = f"MCUCXR_{idx:04d}"
            else:
                patient_str = f"HOSP_{idx:04d}"

            hosp_offset = {
                "nih": 0,
                "shenzhen": 60,
                "montgomery": 120,
            }.get(hospital, 180)
            for img_idx in range(images_per_patient):
                if hospital == "nih":
                    fname = f"{patient_str}_{img_idx:03d}.png"
                elif images_per_patient == 1:
                    fname = f"{patient_str}_{suffix}.png"
                else:
                    fname = f"{patient_str}_{img_idx}.png"

                base_val = 25 + hosp_offset + (idx * 7 + img_idx * 5) % 50
                entry_name = f"dataset/{label}/{fname}"
                variant = (hosp_offset // 10) * 13 + idx * 3 + img_idx
                archive.writestr(
                    entry_name,
                    _synthetic_png_bytes(
                        base_val, delta=15 + img_idx * 5, variant=variant
                    ),
                )


@pytest.fixture
def hospital_raw_dir(tmp_path: Path) -> Path:
    """Create raw directory containing synthetic archives for 3 hospitals."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    _create_hospital_archive(raw_dir / "nih.zip", "nih", 6)
    _create_hospital_archive(raw_dir / "shenzhen.zip", "shenzhen", 6)
    _create_hospital_archive(raw_dir / "montgomery.zip", "montgomery", 6)
    return raw_dir


def test_nih_dataset_generation_integrity(tmp_path: Path) -> None:
    """Verify independent generation integrity for the NIH hospital cohort."""
    raw_dir = tmp_path / "raw_nih"
    out_dir = tmp_path / "out_nih"
    raw_dir.mkdir(parents=True)
    _create_hospital_archive(raw_dir / "nih.zip", "nih", patient_count=8)

    counts = build_dataset(raw_dir, out_dir, seed=42)
    assert sum(sum(split.values()) for split in counts.values()) == 8

    manifest_path = out_dir / "manifest.csv"
    assert manifest_path.is_file()

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 8
    for row in rows:
        assert row["hospital"] == "nih"
        assert row["patient_id"].isdigit()
        assert len(row["patient_id"]) == 8
        img_path = out_dir / row["filename"]
        assert img_path.is_file()
        loaded = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        assert loaded is not None
        assert loaded.shape == (518, 518)


def test_shenzhen_dataset_generation_integrity(tmp_path: Path) -> None:
    """Verify generation integrity for the Shenzhen hospital cohort."""
    raw_dir = tmp_path / "raw_shenzhen"
    out_dir = tmp_path / "out_shenzhen"
    raw_dir.mkdir(parents=True)
    _create_hospital_archive(
        raw_dir / "shenzhen.zip", "shenzhen", patient_count=8
    )

    counts = build_dataset(raw_dir, out_dir, seed=42)
    assert sum(sum(split.values()) for split in counts.values()) == 8

    manifest_path = out_dir / "manifest.csv"
    assert manifest_path.is_file()

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 8
    for row in rows:
        assert row["hospital"] == "shenzhen"
        assert row["patient_id"].startswith("CHNCXR_")
        img_path = out_dir / row["filename"]
        assert img_path.is_file()


def test_montgomery_dataset_generation_integrity(tmp_path: Path) -> None:
    """Verify generation integrity for the Montgomery hospital cohort."""
    raw_dir = tmp_path / "raw_mont"
    out_dir = tmp_path / "out_mont"
    raw_dir.mkdir(parents=True)
    _create_hospital_archive(
        raw_dir / "montgomery.zip", "montgomery", patient_count=8
    )

    counts = build_dataset(raw_dir, out_dir, seed=42)
    assert sum(sum(split.values()) for split in counts.values()) == 8

    manifest_path = out_dir / "manifest.csv"
    assert manifest_path.is_file()

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 8
    for row in rows:
        assert row["hospital"] == "montgomery"
        assert row["patient_id"].startswith("MCUCXR_")
        img_path = out_dir / row["filename"]
        assert img_path.is_file()


def test_cross_hospital_independent_splits(hospital_raw_dir: Path) -> None:
    """Verify source-segmented splits keep hospital cohorts fully isolated."""
    out_dir = hospital_raw_dir.parent / "out_segmented"

    build_dataset(
        hospital_raw_dir,
        out_dir,
        train_archives=("nih.zip", "montgomery.zip"),
        validation_archives=("shenzhen.zip",),
        test_archives=("shenzhen.zip",),
        seed=17,
    )

    with (out_dir / "manifest.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    train_hospitals = {r["hospital"] for r in rows if r["split"] == "train"}
    val_hospitals = {r["hospital"] for r in rows if r["split"] == "val"}
    test_hospitals = {r["hospital"] for r in rows if r["split"] == "test"}

    assert train_hospitals == {"nih", "montgomery"}
    assert val_hospitals == {"shenzhen"}
    assert test_hospitals == {"shenzhen"}

    shenzhen_splits = {r["split"] for r in rows if r["hospital"] == "shenzhen"}
    assert shenzhen_splits == {"val", "test"}


def test_zero_patient_leakage_within_each_hospital(
    hospital_raw_dir: Path,
) -> None:
    """Verify zero patient leakage across train/val/test in each hospital."""
    out_dir = hospital_raw_dir.parent / "out_leakage"
    build_dataset(hospital_raw_dir, out_dir, seed=42)

    with (out_dir / "manifest.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for hosp in ("nih", "shenzhen", "montgomery"):
        hosp_rows = [r for r in rows if r["hospital"] == hosp]
        assert len(hosp_rows) > 0

        patient_splits: dict[str, set[str]] = {}
        for row in hosp_rows:
            patient_splits.setdefault(row["patient_id"], set()).add(
                row["split"]
            )

        leaked_patients = {
            pid: splits
            for pid, splits in patient_splits.items()
            if len(splits) > 1
        }
        assert not leaked_patients, (
            f"Patient leakage detected in hospital {hosp}: {leaked_patients}"
        )


def test_zero_patient_leakage_with_multi_image_patients(
    tmp_path: Path,
) -> None:
    """Verify all images for any single patient are kept in the same split."""
    raw_dir = tmp_path / "raw_multi"
    out_dir = tmp_path / "out_multi"
    raw_dir.mkdir(parents=True)

    _create_hospital_archive(
        raw_dir / "shenzhen.zip",
        "shenzhen",
        patient_count=6,
        images_per_patient=3,
    )

    build_dataset(raw_dir, out_dir, seed=42)

    with (out_dir / "manifest.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 18

    patient_splits: dict[str, set[str]] = {}
    for r in rows:
        patient_splits.setdefault(r["patient_id"], set()).add(r["split"])

    assert all(len(splits) == 1 for splits in patient_splits.values())


def test_validator_detects_zero_hospital_patient_leaks(
    hospital_raw_dir: Path,
) -> None:
    """Verify the validation harness passes with zero patient leaks."""
    out_dir = hospital_raw_dir.parent / "out_validated"
    build_dataset(hospital_raw_dir, out_dir, seed=42)

    res = validate_dataset(
        processed_dir=out_dir,
        report_path=hospital_raw_dir.parent / "validation_report.txt",
    )
    assert res.is_valid is True
    assert len(res.errors) == 0
    assert len(res.patient_leaks) == 0
    assert res.total_images_checked == 18


def test_manifest_required_fields_present(hospital_raw_dir: Path) -> None:
    """Verify manifest.csv contains all required hospital schema fields."""
    out_dir = hospital_raw_dir.parent / "out_manifest_req"
    build_dataset(hospital_raw_dir, out_dir, seed=42)

    manifest_path = out_dir / "manifest.csv"
    assert manifest_path.is_file()

    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        assert fields is not None

        for req in ("filename", "label", "split", "patient_id", "hospital"):
            assert req in fields

        rows = list(reader)

    assert len(rows) == 18
    for row in rows:
        assert (out_dir / row["filename"]).is_file()
        assert row["label"] in ("TB", "Normal")
        assert row["split"] in ("train", "val", "test")
        assert len(row["patient_id"]) > 0
        assert row["hospital"] in ("nih", "shenzhen", "montgomery")


def test_manifest_custom_fields_configuration(
    hospital_raw_dir: Path,
) -> None:
    """Verify manifest_fields can be configured with exact target fields."""
    out_dir = hospital_raw_dir.parent / "out_manifest_custom"
    target_fields = ("filename", "label", "split", "patient_id", "hospital")
    cfg = DatasetConfig(manifest_fields=target_fields)

    build_dataset(hospital_raw_dir, out_dir, config=cfg, seed=42)

    with (out_dir / "manifest.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == target_fields
        rows = list(reader)

    assert len(rows) == 18
    for r in rows:
        assert set(r.keys()) == set(target_fields)
        assert r["hospital"] in ("nih", "shenzhen", "montgomery")


def test_hospital_dataset_deterministic_reproducibility(
    hospital_raw_dir: Path,
) -> None:
    """Verify dataset generation is reproducible across identical seeds."""
    out_1 = hospital_raw_dir.parent / "out_seed_1"
    out_2 = hospital_raw_dir.parent / "out_seed_2"

    counts_1 = build_dataset(hospital_raw_dir, out_1, seed=123)
    counts_2 = build_dataset(hospital_raw_dir, out_2, seed=123)

    assert counts_1 == counts_2

    text_1 = (out_1 / "manifest.csv").read_text(encoding="utf-8")
    text_2 = (out_2 / "manifest.csv").read_text(encoding="utf-8")
    assert text_1 == text_2


def test_build_hospital_datasets_independent_directories(
    hospital_raw_dir: Path,
) -> None:
    """Verify build_hospital_datasets creates independent subdirectories."""
    out_root = hospital_raw_dir.parent / "out_hospitals"
    counts = build_hospital_datasets(
        raw_dir=hospital_raw_dir,
        output_root=out_root,
        seed=42,
    )

    assert set(counts.keys()) == {"nih", "shenzhen", "montgomery"}

    for hospital in ("nih", "shenzhen", "montgomery"):
        hosp_dir = out_root / hospital
        assert hosp_dir.is_dir()
        manifest_path = hosp_dir / "manifest.csv"
        assert manifest_path.is_file()

        with manifest_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == HOSPITAL_MANIFEST_FIELDS
            rows = list(reader)

        assert len(rows) == 6
        patient_splits: dict[str, set[str]] = {}
        for row in rows:
            assert row["hospital"] == hospital
            assert (hosp_dir / row["filename"]).is_file()
            patient_splits.setdefault(row["patient_id"], set()).add(
                row["split"]
            )

        assert all(len(splits) == 1 for splits in patient_splits.values())


def test_build_hospital_datasets_custom_hospitals(
    hospital_raw_dir: Path,
) -> None:
    """Verify building only selected hospitals."""
    out_root = hospital_raw_dir.parent / "out_nih_only"
    counts = build_hospital_datasets(
        raw_dir=hospital_raw_dir,
        output_root=out_root,
        hospitals=["nih"],
        seed=42,
    )
    assert set(counts.keys()) == {"nih"}
    assert (out_root / "nih").is_dir()
    assert not (out_root / "shenzhen").exists()
    assert not (out_root / "montgomery").exists()


def test_build_hospital_datasets_custom_split_ratios(
    hospital_raw_dir: Path,
) -> None:
    """Verify custom split ratios are applied."""
    out_root = hospital_raw_dir.parent / "out_ratios"
    counts = build_hospital_datasets(
        raw_dir=hospital_raw_dir,
        output_root=out_root,
        hospitals=["shenzhen"],
        split_ratios={"train": 0.6, "val": 0.2, "test": 0.2},
        seed=42,
    )
    assert "shenzhen" in counts
    assert "train" in counts["shenzhen"]
    assert "val" in counts["shenzhen"]
    assert "test" in counts["shenzhen"]


def test_build_hospital_datasets_missing_hospital_raises(
    hospital_raw_dir: Path,
) -> None:
    """Verify error when hospital has no matching images."""
    out_root = hospital_raw_dir.parent / "out_missing"
    with pytest.raises(ValueError, match="No valid labelled images found"):
        build_hospital_datasets(
            raw_dir=hospital_raw_dir,
            output_root=out_root,
            hospitals=["nonexistent_hospital"],
        )


def test_cli_build_hospitals_help():
    """Verify CLI --help for build-hospitals command."""
    result = runner.invoke(app, ["data", "build-hospitals", "--help"])
    assert result.exit_code == 0
    assert "--output-root" in result.stdout
    assert "--hospital" in result.stdout
    assert "--seed" in result.stdout


def test_cli_build_hospitals_execution(hospital_raw_dir: Path):
    """Verify CLI data build-hospitals execution outputs JSON."""
    out_root = hospital_raw_dir.parent / "out_cli"
    result = runner.invoke(
        app,
        [
            "data",
            "build-hospitals",
            "--input-dir",
            str(hospital_raw_dir),
            "--output-root",
            str(out_root),
            "--hospital",
            "nih",
            "--hospital",
            "montgomery",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "nih" in payload
    assert "montgomery" in payload
    assert "shenzhen" not in payload
    assert (out_root / "nih" / "manifest.csv").is_file()
    assert (out_root / "montgomery" / "manifest.csv").is_file()


def test_materialized_processed_hospitals_integrity():
    """Verify materialized datasets in data/processed_hospitals if present."""
    root = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed_hospitals"
    )
    if not root.is_dir():
        pytest.skip("data/processed_hospitals not yet materialized")

    for hospital in ("nih", "shenzhen", "montgomery"):
        hosp_dir = root / hospital
        if not hosp_dir.is_dir():
            pytest.skip(f"Hospital {hospital} directory not found")

        manifest_path = hosp_dir / "manifest.csv"
        if not manifest_path.is_file():
            pytest.skip(
                f"Hospital {hospital} dataset not fully materialized yet"
            )

        for split in ("train", "val", "test"):
            for label in ("TB", "Normal"):
                split_dir = hosp_dir / split / label
                assert split_dir.is_dir(), f"Missing {split_dir}"

        assert manifest_path.is_file(), f"Missing {manifest_path}"

        with manifest_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == HOSPITAL_MANIFEST_FIELDS
            rows = list(reader)

        assert len(rows) > 0

        patient_splits: dict[str, set[str]] = {}
        for r in rows:
            assert r["hospital"] == hospital
            assert (hosp_dir / r["filename"]).is_file()
            patient_splits.setdefault(r["patient_id"], set()).add(r["split"])

        for pid, splits in patient_splits.items():
            assert len(splits) == 1, (
                f"Patient leakage for {pid} across {splits}"
            )
