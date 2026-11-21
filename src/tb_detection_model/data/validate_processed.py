"""Data validation for the processed chest X-ray dataset."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, TextIO

LOGGER = logging.getLogger(__name__)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_MANIFEST = Path("data/processed/manifest.csv")
DEFAULT_REPORT = Path("reports/data_validation.txt")
VALID_LABELS = frozenset({"TB", "Normal"})
VALID_SPLITS = frozenset({"train", "val", "test"})
PNG_HEADER = b"\x89PNG\r\n\x1a\n"


@dataclass
class ValidationResult:
    """Summary record of processed dataset validation checks."""

    is_valid: bool
    total_images_checked: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    distribution: dict[str, dict[str, int]] = field(default_factory=dict)
    patient_leaks: dict[str, list[str]] = field(default_factory=dict)
    duplicate_files: list[str] = field(default_factory=list)
    unreferenced_files: list[str] = field(default_factory=list)
    report_path: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        """Convert validation result to dictionary format."""
        return {
            "is_valid": self.is_valid,
            "total_images_checked": self.total_images_checked,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": self.errors,
            "warnings": self.warnings,
            "distribution": self.distribution,
            "patient_leaks": self.patient_leaks,
            "duplicate_files": self.duplicate_files,
            "unreferenced_files": self.unreferenced_files,
            "report_path": str(self.report_path) if self.report_path else None,
        }


def is_valid_png(path: Path) -> bool:
    """Return True if path points to a non-empty file with valid PNG header."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as f:
            header = f.read(8)
        return header == PNG_HEADER
    except Exception:
        return False


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Load rows from processed manifest CSV file."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def compute_histogram(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, int]]:
    """Return nested dict mapping split -> label -> count."""
    hist: dict[str, dict[str, int]] = {}
    for row in rows:
        split = row.get("split", "unknown")
        label = row.get("label", "unknown")
        split_dict = hist.setdefault(split, {})
        split_dict[label] = split_dict.get(label, 0) + 1
    return hist


def find_patient_leaks(
    rows: list[dict[str, str]],
) -> dict[str, list[str]]:
    """Find patient IDs that appear across multiple splits."""
    patient_splits: dict[str, set[str]] = {}
    for row in rows:
        pid = row.get("patient_id")
        split = row.get("split")
        if pid and split:
            patient_splits.setdefault(pid, set()).add(split)

    leaks: dict[str, list[str]] = {}
    for pid, splits in sorted(patient_splits.items()):
        if len(splits) > 1:
            leaks[pid] = sorted(splits)
    return leaks


def find_duplicate_files(rows: list[dict[str, str]]) -> list[str]:
    """Find filenames that appear multiple times in the manifest."""
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        fname = row.get("filename")
        if fname:
            if fname in seen:
                duplicates.add(fname)
            seen.add(fname)
    return sorted(duplicates)


def _write_report_header(
    f: TextIO,
    errors: list[str],
    warnings: list[str],
    hist: dict[str, dict[str, int]],
) -> None:
    """Write report header, status, errors, and class distribution."""
    f.write("=" * 60 + "\n")
    f.write("TB Chest X-Ray Processed Dataset Validation Report\n")
    f.write("=" * 60 + "\n\n")

    if errors:
        f.write(f"STATUS: FAILED ({len(errors)} error(s))\n\n")
        f.write("Errors:\n")
        for err in errors:
            f.write(f"  [ERROR] {err}\n")
        f.write("\n")
    else:
        f.write("STATUS: PASSED (All validation checks passed)\n\n")

    if warnings:
        f.write(f"Warnings ({len(warnings)}):\n")
        for warn in warnings:
            f.write(f"  [WARN]  {warn}\n")
        f.write("\n")

    f.write("Label Distribution per Split:\n")
    for split, lbls in sorted(hist.items()):
        counts_str = ", ".join(f"{k}: {v}" for k, v in sorted(lbls.items()))
        f.write(f"  - {split}: {counts_str}\n")
    f.write("\n")


def _write_report_findings(
    f: TextIO,
    patient_leaks: dict[str, list[str]],
    duplicates: list[str],
    unreferenced: list[str],
) -> None:
    """Write patient leakage, duplicate filenames, and orphan file audits."""
    if patient_leaks:
        f.write(f"Patient ID Leaks Across Splits ({len(patient_leaks)}):\n")
        for pid, splits in sorted(patient_leaks.items()):
            f.write(f"  - {pid} appears in: {', '.join(splits)}\n")
        f.write("\n")
    else:
        f.write("Patient Leakage: None (Strict patient grouping intact)\n\n")

    if duplicates:
        f.write(f"Duplicate Filenames ({len(duplicates)}):\n")
        for dup in duplicates:
            f.write(f"  - {dup}\n")
        f.write("\n")

    if unreferenced:
        f.write(f"Unreferenced PNGs on Disk ({len(unreferenced)}):\n")
        for unf in unreferenced[:20]:
            f.write(f"  - {unf}\n")
        if len(unreferenced) > 20:
            f.write(f"  ... and {len(unreferenced) - 20} more\n")
        f.write("\n")


def write_validation_report(
    report_path: Path,
    errors: list[str],
    warnings: list[str],
    hist: dict[str, dict[str, int]],
    patient_leaks: dict[str, list[str]],
    duplicates: list[str],
    unreferenced: list[str],
) -> None:
    """Write human-readable validation summary to text file."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        _write_report_header(f, errors, warnings, hist)
        _write_report_findings(f, patient_leaks, duplicates, unreferenced)


def _validate_image_file(
    img_path: Path,
    rel_fname: str,
    label: str,
    split: str,
) -> tuple[list[str], list[str], bool]:
    """Validate existence, header, and folder structure for an image."""
    errs: list[str] = []
    warns: list[str] = []

    if not img_path.is_file():
        errs.append(f"File missing on disk: {img_path}")
        return errs, warns, False

    if not is_valid_png(img_path):
        errs.append(f"Corrupted or invalid PNG header: {img_path}")

    parts = Path(rel_fname).parts
    if len(parts) >= 3:
        path_split, path_label = parts[0], parts[1]
        if path_split != split:
            warns.append(
                f"{rel_fname}: path split '{path_split}' != "
                f"manifest split '{split}'"
            )
        if path_label != label:
            errs.append(
                f"{rel_fname}: path label '{path_label}' != "
                f"manifest label '{label}'"
            )

    return errs, warns, True


def _audit_manifest_images(
    rows: list[dict[str, str]],
    processed_dir: Path,
) -> tuple[list[str], list[str], set[Path], int]:
    """Validate all individual images referenced in manifest."""
    errors: list[str] = []
    warnings: list[str] = []
    manifest_paths: set[Path] = set()
    checked_count = 0

    for idx, row in enumerate(rows, start=1):
        rel_fname = row.get("filename", "").strip()
        label = row.get("label", "").strip()
        split = row.get("split", "").strip()

        if not rel_fname:
            errors.append(f"Row {idx}: missing 'filename'")
            continue

        if label not in VALID_LABELS:
            errors.append(f"Row {idx} ({rel_fname}): invalid label '{label}'")

        if split not in VALID_SPLITS:
            errors.append(f"Row {idx} ({rel_fname}): invalid split '{split}'")

        img_path = processed_dir / rel_fname
        manifest_paths.add(img_path.resolve())

        e, w, ok = _validate_image_file(img_path, rel_fname, label, split)
        errors.extend(e)
        warnings.extend(w)
        if ok:
            checked_count += 1

    return errors, warnings, manifest_paths, checked_count


def validate_dataset(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    manifest_path: Path | None = None,
    report_path: Path | None = DEFAULT_REPORT,
) -> ValidationResult:
    """Validate processed dataset images, manifest consistency, and splits."""
    if not processed_dir.is_dir():
        return ValidationResult(
            is_valid=False,
            errors=[f"Processed directory does not exist: {processed_dir}"],
        )

    mpath = manifest_path or (processed_dir / "manifest.csv")
    if not mpath.is_file():
        return ValidationResult(
            is_valid=False,
            errors=[f"Manifest file not found: {mpath}"],
        )

    rows = load_manifest(mpath)
    if not rows:
        return ValidationResult(
            is_valid=False,
            errors=["Manifest file is empty."],
        )

    hist = compute_histogram(rows)
    leaks = find_patient_leaks(rows)
    duplicates = find_duplicate_files(rows)

    errors: list[str] = [
        f"Patient '{pid}' is leaked across splits: {splits}"
        for pid, splits in leaks.items()
    ]
    errors.extend([f"Duplicate filename: {d}" for d in duplicates])

    e, warns, manifest_paths, checked = _audit_manifest_images(
        rows, processed_dir
    )
    errors.extend(e)

    disk_pngs = {p.resolve() for p in processed_dir.rglob("*.png")}
    unref = [
        str(p.relative_to(processed_dir))
        for p in sorted(disk_pngs - manifest_paths)
    ]
    if unref:
        warns.append(f"Found {len(unref)} PNG(s) on disk not in manifest.")

    if report_path:
        write_validation_report(
            report_path, errors, warns, hist, leaks, duplicates, unref
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        total_images_checked=checked,
        errors=errors,
        warnings=warns,
        distribution=hist,
        patient_leaks=leaks,
        duplicate_files=duplicates,
        unreferenced_files=unref,
        report_path=report_path,
    )


def main() -> None:
    """CLI entry point for dataset validation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    LOGGER.info("Starting processed dataset validation...")
    result = validate_dataset()
    if result.is_valid:
        LOGGER.info(
            "Validation successful: %d images validated with 0 errors.",
            result.total_images_checked,
        )
    else:
        LOGGER.error(
            "Validation failed: %d errors found across %d images.",
            len(result.errors),
            result.total_images_checked,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
