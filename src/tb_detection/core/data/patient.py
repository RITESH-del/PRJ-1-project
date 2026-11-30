"""Patient ID parsing, namespacing, and log anonymization utilities."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

BELARUS_FILENAME_REGEX = re.compile(
    r"^(?P<patient>P\d+)C\d+X\d+$", re.IGNORECASE
)
TRAILING_INDEX_REGEX = re.compile(r"^(?P<patient>.+)_\d+$")
NIH_FILENAME_REGEX = re.compile(r"^\d{8}_\d+$")


def parse_patient_id(filename: str) -> str:
    """Extract canonical patient ID across NIH, Belarus, Shenzhen, Montgomery.

    - Belarus/NIAID filenames ``P<patient>C<case>X<xray>.png`` map all
      cases/exams of the same patient under ``P<patient>``.
    - Underscore-indexed filenames ``<id>_<idx>.png`` (NIH, Shenzhen,
      Montgomery) strip the trailing ``_\\d+`` index.
    """
    stem = Path(filename).stem
    belarus_match = BELARUS_FILENAME_REGEX.match(stem)
    if belarus_match:
        return belarus_match.group("patient").upper()

    idx_match = TRAILING_INDEX_REGEX.match(stem)
    if idx_match:
        return idx_match.group("patient")
    return stem


def resolve_patient_namespace(
    filename: str,
    archive: Path | str,
    *,
    montgomery_prefix: str = "MCUCXR_",
    shenzhen_prefix: str = "CHNCXR_",
    nih_pattern: str = r"^\d{8}_\d+$",
) -> str:
    """Resolve source namespace so unrelated patient IDs never collide."""
    stem = Path(filename).stem
    if stem.startswith(montgomery_prefix):
        return "montgomery"
    if stem.startswith(shenzhen_prefix):
        return "shenzhen"
    if re.match(nih_pattern, stem):
        return "nih"
    if BELARUS_FILENAME_REGEX.match(stem):
        return "belarus"
    return Path(archive).stem


def build_patient_key(
    filename: str,
    archive: Path | str,
    *,
    montgomery_prefix: str = "MCUCXR_",
    shenzhen_prefix: str = "CHNCXR_",
    nih_pattern: str = r"^\d{8}_\d+$",
) -> str:
    """Build namespaced ``namespace:patient_id`` grouping key."""
    ns = resolve_patient_namespace(
        filename,
        archive,
        montgomery_prefix=montgomery_prefix,
        shenzhen_prefix=shenzhen_prefix,
        nih_pattern=nih_pattern,
    )
    pid = parse_patient_id(filename)
    return f"{ns}:{pid}"


def anonymize_patient_id(patient_id: str, salt: str = "") -> str:
    """Return deterministic SHA-256 pseudonym for safe plain-text logging."""
    payload = f"{salt}:{patient_id}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return f"pt_{digest}"
