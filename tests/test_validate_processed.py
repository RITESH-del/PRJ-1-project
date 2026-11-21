"""Unit tests for dataset validation utilities."""

import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tb_detection_model.cli import app
from tb_detection_model.data.validate_processed import (
    compute_histogram,
    find_duplicate_files,
    find_patient_leaks,
    is_valid_png,
    validate_dataset,
)


@pytest.fixture
def sample_dataset(tmp_path: Path) -> Path:
    """Create a temporary valid processed dataset fixture."""
    root = tmp_path / "processed"
    manifest_rows = []

    # Create dummy PNG image bytes (valid PNG magic header)
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32

    for split in ("train", "val", "test"):
        for label in ("TB", "Normal"):
            folder = root / split / label
            folder.mkdir(parents=True)
            for i in range(2):
                filename = f"{split}/{label}/sample_{i}.png"
                img_path = root / filename
                img_path.write_bytes(png_bytes)
                manifest_rows.append(
                    {
                        "filename": filename,
                        "label": label,
                        "split": split,
                        "patient_id": f"P_{split}_{label}_{i}",
                        "source": "fixture",
                    }
                )

    mpath = root / "manifest.csv"
    with mpath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "label", "split", "patient_id", "source"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return root


def test_is_valid_png(tmp_path: Path) -> None:
    valid_file = tmp_path / "valid.png"
    valid_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"extra_bytes")
    assert is_valid_png(valid_file) is True

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    assert is_valid_png(empty_file) is False

    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"NOT_A_PNG")
    assert is_valid_png(corrupt_file) is False


def test_manifest_parsing_and_histogram() -> None:
    rows = [
        {"filename": "a.png", "label": "TB", "split": "train"},
        {"filename": "b.png", "label": "Normal", "split": "train"},
        {"filename": "c.png", "label": "TB", "split": "test"},
    ]
    hist = compute_histogram(rows)
    assert hist["train"]["TB"] == 1
    assert hist["train"]["Normal"] == 1
    assert hist["test"]["TB"] == 1


def test_find_patient_leaks() -> None:
    rows_clean = [
        {"patient_id": "P1", "split": "train"},
        {"patient_id": "P2", "split": "test"},
    ]
    assert len(find_patient_leaks(rows_clean)) == 0

    rows_leaked = [
        {"patient_id": "P1", "split": "train"},
        {"patient_id": "P1", "split": "test"},
    ]
    leaks = find_patient_leaks(rows_leaked)
    assert "P1" in leaks
    assert leaks["P1"] == ["test", "train"]


def test_find_duplicate_files() -> None:
    rows = [
        {"filename": "train/Normal/1.png"},
        {"filename": "test/Normal/2.png"},
        {"filename": "train/Normal/1.png"},
    ]
    duplicates = find_duplicate_files(rows)
    assert duplicates == ["train/Normal/1.png"]


def test_validate_dataset_success(
    sample_dataset: Path, tmp_path: Path
) -> None:
    report_file = tmp_path / "report.txt"
    res = validate_dataset(
        processed_dir=sample_dataset,
        report_path=report_file,
    )
    assert res.is_valid is True
    assert res.total_images_checked == 12
    assert len(res.errors) == 0
    assert report_file.exists()


def test_validate_dataset_detects_missing_file(
    sample_dataset: Path, tmp_path: Path
) -> None:
    # Delete one file to trigger validation failure
    missing_target = sample_dataset / "train" / "TB" / "sample_0.png"
    missing_target.unlink()

    res = validate_dataset(
        processed_dir=sample_dataset,
        report_path=tmp_path / "report.txt",
    )
    assert res.is_valid is False
    assert any("File missing on disk" in err for err in res.errors)


def test_data_validate_cli(sample_dataset: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    report_file = tmp_path / "cli_report.txt"
    result = runner.invoke(
        app,
        [
            "data",
            "validate",
            "--processed-dir",
            str(sample_dataset),
            "--report",
            str(report_file),
        ],
    )
    assert result.exit_code == 0
    assert "Validation successful" in result.output
    assert report_file.exists()
