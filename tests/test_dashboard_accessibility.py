"""Dashboard Section 11 accessibility, contrast, and JS syntax checks."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _chan(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast_ratio(c1: str, c2: str) -> float:
    l1 = _relative_luminance(c1)
    l2 = _relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_wcag_contrast_and_aria_compliance() -> None:
    """Verify primary theme contrast >= 4.5:1 (WCAG AA) and chart ARIA."""
    css = Path("dashboard/styles.css").read_text(encoding="utf-8")
    bg_m = re.search(r"--bg:\s*(#[0-9a-fA-F]{6})", css)
    panel_m = re.search(r"--surface:\s*(#[0-9a-fA-F]{6})", css)
    fg_m = re.search(r"--text:\s*(#[0-9a-fA-F]{6})", css)
    assert bg_m and panel_m and fg_m
    assert _contrast_ratio(fg_m.group(1), bg_m.group(1)) >= 7.0
    assert _contrast_ratio(fg_m.group(1), panel_m.group(1)) >= 7.0

    html = Path("dashboard/index.html").read_text(encoding="utf-8")
    assert 'role="tablist"' in html or "nav" in html
    assert "<main" in html and "</main>" in html
    assert "viewport" in html

    js = Path("dashboard/app.js").read_text(encoding="utf-8")
    assert 'role="img"' in js
    assert "aria-label" in js

    node_bin = shutil.which("node")
    if node_bin:
        res = subprocess.run(
            [node_bin, "--check", "dashboard/app.js"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
