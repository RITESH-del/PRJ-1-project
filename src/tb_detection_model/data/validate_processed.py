"""Compatibility shim for ``tb_detection.core.data.validate``."""

from __future__ import annotations

from tb_detection.core.data.validate import (
    DEFAULT_MANIFEST,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORT,
    PNG_HEADER,
    VALID_LABELS,
    VALID_SPLITS,
    ValidationResult,
    compute_histogram,
    find_duplicate_files,
    find_patient_leaks,
    is_valid_png,
    load_manifest,
    main,
    validate_dataset,
    validate_split_ref,
    write_validation_report,
)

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

if __name__ == "__main__":
    main()
