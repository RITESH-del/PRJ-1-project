"""Tests for clinical Streamlit dashboard UI constraints and local fonts."""

from __future__ import annotations

from pathlib import Path
import tomllib


def test_no_emojis_in_source() -> None:
    """Ensure streamlit_app.py and charts remain free of emojis."""
    for target in (
        Path("streamlit_app.py"),
        Path("src/tb_detection/core/eval/charts.py"),
        Path("src/tb_detection/core/eval/sentences.py"),
    ):
        text = target.read_text(encoding="utf-8")
        allowed_unicode = {
            0x2014,
            0x2013,
            0x2018,
            0x2019,
            0x201C,
            0x201D,
            0x2264,
            0x2265,
            0x00B1,
            0x2192,
        }
        emojis = [
            c
            for c in text
            if ord(c) > 0x2000 and ord(c) not in allowed_unicode
        ]
        assert len(emojis) == 0, f"{target} unwanted chars: {set(emojis)}"


def test_local_sil_ofl_fonts_and_no_external_cdn() -> None:
    """Verify bundled SIL OFL fonts, static serving config, and zero CDN."""
    fonts_dir = Path("static/fonts")
    required = [
        "SourceSans3-Regular.ttf",
        "SourceSans3-SemiBold.ttf",
        "SourceSans3-Bold.ttf",
        "SourceSerif4-Regular.ttf",
        "SourceSerif4-Bold.ttf",
        "IBMPlexMono-Regular.ttf",
        "SourceSans3-OFL.txt",
        "SourceSerif4-OFL.txt",
        "IBMPlexMono-OFL.txt",
    ]
    for fname in required:
        fpath = fonts_dir / fname
        assert fpath.is_file(), f"Missing bundled font/license: {fpath}"
        assert fpath.stat().st_size > 100

    cfg = tomllib.loads(Path(".streamlit/config.toml").read_text("utf-8"))
    assert cfg["client"]["toolbarMode"] == "minimal"
    assert cfg["server"]["enableStaticServing"] is True

    for src in (
        "streamlit_app.py",
        "src/tb_detection/core/eval/charts.py",
        "src/tb_detection/core/eval/pdf_report.py",
    ):
        txt = Path(src).read_text("utf-8")
        assert "fonts.googleapis.com" not in txt
        assert "fonts.gstatic.com" not in txt
        assert "cdnjs." not in txt
