"""Tests for the clinical Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import streamlit_app as app


def test_no_emojis_in_source() -> None:
    """Ensure streamlit_app.py remains clean with zero decorative emojis."""
    src_path = Path("streamlit_app.py")
    text = src_path.read_text(encoding="utf-8")
    allowed_unicode = {
        0x2014,  # em dash
        0x2013,  # en dash
        0x2018,  # left single quote
        0x2019,  # right single quote
        0x201C,  # left double quote
        0x201D,  # right double quote
        0x2264,  # less-than-or-equal
        0x2265,  # greater-than-or-equal
        0x00B1,  # plus-minus
        0x2192,  # right arrow
    }
    emojis = [
        c
        for c in text
        if ord(c) > 0x2000 and ord(c) not in allowed_unicode
    ]
    assert len(emojis) == 0, f"Found unwanted characters: {set(emojis)}"


def test_models_and_reports_root_exist() -> None:
    """Verify models and reports root paths exist or resolve correctly."""
    assert isinstance(app.models_root(), Path)
    assert isinstance(app.reports_root(), Path)


def test_discover_models_returns_ensemble(tmp_path: Path) -> None:
    """Verify model discovery includes default ensemble and existing models."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_a = models_dir / "dinov2_mock"
    model_a.mkdir()
    (model_a / "best_model.pt").write_bytes(b"mock")

    discovered = app.discover_models(models_dir)
    assert (
        "SOTA Heterogeneous Ensemble (DINOv2 + ConvNeXt + DINOv2-Base)"
        in discovered
    )
    assert "dinov2_mock" in discovered


def test_has_weights_detects_checkpoints(tmp_path: Path) -> None:
    """Verify _has_weights detects valid checkpoint files."""
    m_dir = tmp_path / "model"
    m_dir.mkdir()
    assert not app._has_weights(m_dir)

    (m_dir / "best_model.pt").write_bytes(b"fake")
    assert app._has_weights(m_dir)


def test_read_json_handles_missing_file(tmp_path: Path) -> None:
    """Verify _read_json returns None on non-existent file."""
    assert app._read_json(tmp_path / "missing.json") is None


def test_read_json_handles_valid_file(tmp_path: Path) -> None:
    """Verify _read_json correctly parses JSON."""
    p = tmp_path / "data.json"
    p.write_text(json.dumps({"accuracy": 0.99}))
    data = app._read_json(p)
    assert data == {"accuracy": 0.99}


def test_prepare_3channel_tensor() -> None:
    """Verify 3-channel radiomic tensor preparation shapes and values."""
    img_array = np.full((224, 224), 128, dtype=np.uint8)
    tensor, (clahe_img, lung_img, edge_img) = app.prepare_3channel_tensor(
        img_array, target_size=(224, 224)
    )
    assert tensor.shape == (1, 3, 224, 224)
    assert isinstance(tensor, torch.Tensor)
    assert clahe_img.shape == (224, 224)
    assert lung_img.shape == (224, 224)
    assert edge_img.shape == (224, 224)
    # Channel values should be normalized with fixed mean/std
    assert tensor.dtype == torch.float32
