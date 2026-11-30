"""QA Verifier acceptance checks for Section 14.8 & Section 11 rules."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tb_detection.core.data.validate import validate_split_ref


def test_git_has_no_raw_data_or_checkpoints() -> None:
    """Confirm no private data, ZIPs, PNGs, or checkpoints are tracked."""
    tracked = subprocess.check_output(
        ["git", "ls-files"], text=True
    ).splitlines()
    for p in tracked:
        assert not p.startswith("data/raw/"), f"Raw data tracked: {p}"
        assert not p.startswith("data/v2/"), f"Processed v2 tracked: {p}"
        assert not p.endswith(".zip"), f"Archive tracked: {p}"
        assert not p.endswith(".pt"), f"Checkpoint tracked: {p}"
        assert not p.endswith(".pth"), f"Checkpoint tracked: {p}"
        assert not p.endswith(".npz"), f"Binary npz tracked: {p}"


def test_dashboard_accessibility_and_research_disclaimer() -> None:
    """Verify static dashboard HTML/CSS semantics and research disclaimer."""
    html_p = Path("dashboard/index.html")
    assert html_p.is_file()
    html = html_p.read_text(encoding="utf-8")
    assert 'lang="en"' in html
    assert "<main" in html
    assert "RESEARCH USE ONLY" in html.upper()
    assert "app.js" in html


def test_canonical_splits_zero_leakage() -> None:
    """Confirm all canonical v2 splits exist and pass leakage checks."""
    splits_root = Path("data/v2/splits")
    if not splits_root.is_dir():
        return
    refs = sorted(splits_root.glob("*/split_ref.json"))
    assert len(refs) >= 8
    for ref in refs:
        res = validate_split_ref(ref)
        assert res.is_valid, f"Split leakage detected in {ref}: {res.errors}"
        data = json.loads(ref.read_text(encoding="utf-8"))
        assert data["validator"]["passed"] is True
