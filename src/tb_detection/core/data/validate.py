"""Dataset validation for patient leakage, pHash duplicates, and integrity."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from tb_detection.core.data.dedup import (
    DuplicateCluster,
    PerceptualSignature,
    compute_image_signature,
    find_cross_split_duplicates,
)
from tb_detection.core.data.manifest import load_manifest_rows
from tb_detection.core.data.patient import (
    BELARUS_FILENAME_REGEX,
    anonymize_patient_id,
    parse_patient_id,
)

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
    phash_leaks: list[dict[str, Any]] = field(default_factory=list)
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
            "patient_leaks": {
                anonymize_patient_id(k): v
                for k, v in self.patient_leaks.items()
            },
            "duplicate_files": self.duplicate_files,
            "phash_leaks": self.phash_leaks,
            "unreferenced_files": self.unreferenced_files,
            "report_path": (
                str(self.report_path) if self.report_path else None
            ),
        }


def is_valid_png(path: Path) -> bool:
    """Return True if path points to a non-empty file with valid PNG header."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as f:
            header = f.read(8)
        return header == PNG_HEADER
    except OSError:
        return False


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Load rows from processed manifest CSV or Parquet file."""
    return load_manifest_rows(manifest_path)


def compute_histogram(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, int]]:
    """Return nested dict mapping ``split -> label -> count``."""
    hist: dict[str, dict[str, int]] = {}
    for row in rows:
        split = row.get("split", "unknown")
        label = row.get("label", "unknown")
        split_dict = hist.setdefault(split, {})
        split_dict[label] = split_dict.get(label, 0) + 1
    return hist


def _canonical_patient_from_row(row: dict[str, str]) -> str | None:
    pid = (row.get("patient_id") or "").strip()
    fname = (row.get("filename") or "").strip()
    if pid:
        belarus_match = BELARUS_FILENAME_REGEX.match(pid)
        if belarus_match:
            return belarus_match.group("patient").upper()
        return pid
    if fname:
        return parse_patient_id(fname)
    return None


def find_patient_leaks(
    rows: list[dict[str, str]],
) -> dict[str, list[str]]:
    """Find patient IDs (including Belarus ``P*``) across multiple splits."""
    patient_splits: dict[str, set[str]] = {}
    for row in rows:
        pid = _canonical_patient_from_row(row)
        split = (row.get("split") or "").strip()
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
    phash_leaks: list[dict[str, Any]],
    unreferenced: list[str],
) -> None:
    if patient_leaks:
        f.write(f"Patient ID Leaks Across Splits ({len(patient_leaks)}):\n")
        for pid, splits in sorted(patient_leaks.items()):
            anon = anonymize_patient_id(pid)
            f.write(f"  - {anon} appears in: {', '.join(splits)}\n")
        f.write("\n")
    else:
        f.write("Patient Leakage: None (Strict patient grouping intact)\n\n")

    if phash_leaks:
        f.write(
            f"Perceptual-Hash Near-Duplicate Cross-Split Leaks "
            f"({len(phash_leaks)}):\n"
        )
        for item in phash_leaks:
            f.write(
                f"  - cluster={item['cluster_id']} splits={item['splits']} "
                f"members={item['count']}\n"
            )
        f.write("\n")
    else:
        f.write("Perceptual-Hash Cross-Split Overlap: None\n\n")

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
    phash_leaks: list[dict[str, Any]] | None = None,
) -> None:
    """Write anonymized human-readable validation summary to text file."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        _write_report_header(f, errors, warnings, hist)
        _write_report_findings(
            f, patient_leaks, duplicates, phash_leaks or [], unreferenced
        )


def _validate_image_file(
    img_path: Path,
    rel_fname: str,
    label: str,
    split: str,
) -> tuple[list[str], list[str], bool]:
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
) -> tuple[list[str], list[str], set[Path], int, list[PerceptualSignature]]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest_paths: set[Path] = set()
    signatures: list[PerceptualSignature] = []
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
            sig = compute_image_signature(
                img_path,
                image_id=rel_fname,
                filename=rel_fname,
                split=split,
                patient_id=anonymize_patient_id(
                    _canonical_patient_from_row(row) or rel_fname
                ),
            )
            if sig is not None:
                signatures.append(sig)

    return errors, warnings, manifest_paths, checked_count, signatures


def _format_phash_leaks(
    clusters: list[DuplicateCluster],
) -> tuple[list[dict[str, Any]], list[str]]:
    phash_leaks: list[dict[str, Any]] = []
    errors: list[str] = []
    for cluster in clusters:
        entry = {
            "cluster_id": cluster.cluster_id,
            "splits": list(cluster.splits),
            "count": len(cluster.members),
            "representative": cluster.representative,
            "members": [m.filename for m in cluster.members],
        }
        phash_leaks.append(entry)
        errors.append(
            f"Perceptual-hash near-duplicate cluster #{cluster.cluster_id} "
            f"leaks across splits {list(cluster.splits)} "
            f"(n={len(cluster.members)})"
        )
    return phash_leaks, errors


def validate_dataset(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    manifest_path: Path | None = None,
    report_path: Path | None = DEFAULT_REPORT,
    *,
    check_phash: bool = True,
    max_phash_dist: int = 2,
    max_dhash_dist: int = 2,
) -> ValidationResult:
    """Validate processed dataset images, manifest, patient & pHash leaks."""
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
        f"Patient '{anonymize_patient_id(pid)}' is leaked across splits: "
        f"{splits}"
        for pid, splits in leaks.items()
    ]
    errors.extend([f"Duplicate filename: {d}" for d in duplicates])

    e, warns, manifest_paths, checked, signatures = _audit_manifest_images(
        rows, processed_dir
    )
    errors.extend(e)

    phash_leaks: list[dict[str, Any]] = []
    if check_phash and len(signatures) >= 2:
        cross_clusters = find_cross_split_duplicates(
            signatures,
            max_phash_dist=max_phash_dist,
            max_dhash_dist=max_dhash_dist,
        )
        phash_leaks, phash_errors = _format_phash_leaks(cross_clusters)
        errors.extend(phash_errors)

    disk_pngs = {p.resolve() for p in processed_dir.rglob("*.png")}
    unref = [
        str(p.relative_to(processed_dir))
        for p in sorted(disk_pngs - manifest_paths)
    ]
    if unref:
        warns.append(f"Found {len(unref)} PNG(s) on disk not in manifest.")

    if report_path:
        write_validation_report(
            report_path,
            errors,
            warns,
            hist,
            leaks,
            duplicates,
            unref,
            phash_leaks=phash_leaks,
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        total_images_checked=checked,
        errors=errors,
        warnings=warns,
        distribution=hist,
        patient_leaks=leaks,
        duplicate_files=duplicates,
        phash_leaks=phash_leaks,
        unreferenced_files=unref,
        report_path=report_path,
    )


def validate_split_ref(split_ref_path: Path) -> ValidationResult:
    """Validate dataset referenced by a ``split_ref.json`` or manifest."""
    import json

    if split_ref_path.suffix.lower() == ".csv":
        return validate_dataset(
            processed_dir=split_ref_path.parent,
            manifest_path=split_ref_path,
            report_path=None,
        )
    data = json.loads(split_ref_path.read_text(encoding="utf-8"))
    processed_dir = Path(data.get("processed_dir", str(split_ref_path.parent)))
    manifest_raw = data.get("manifest_path")
    manifest_path = Path(manifest_raw) if manifest_raw else None
    return validate_dataset(
        processed_dir=processed_dir,
        manifest_path=manifest_path,
        report_path=None,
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


__all__ = [
    "DEFAULT_MANIFEST",
    "DEFAULT_PROCESSED_DIR",
    "DEFAULT_REPORT",
    "PNG_HEADER",
    "VALID_LABELS",
    "VALID_SPLITS",
    "ValidationResult",
    "compute_histogram",
    "find_duplicate_files",
    "find_patient_leaks",
    "is_valid_png",
    "load_manifest",
    "main",
    "validate_dataset",
    "validate_split_ref",
    "write_validation_report",
]
