"""Unit and regression tests for LOHO fold training and evaluation."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from scripts.train_and_eval_loho_folds import (
    FocalLoss,
    _apply_augmentation,
    _gather_hospital_samples,
    build_dinov2_model,
)


def test_focal_loss_computation() -> None:
    """Verify FocalLoss computes valid loss with class weighting."""
    loss_fn = FocalLoss(alpha=0.65, gamma=2.0)
    logits = torch.tensor([[2.0, -2.0], [-1.5, 1.5]], requires_grad=True)
    targets = torch.tensor([0, 1])

    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert float(loss.item()) > 0.0

    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))


def test_apply_augmentation() -> None:
    """Verify data augmentation preserves shape and dtype."""
    img = np.full((100, 100), 128, dtype=np.uint8)
    aug = _apply_augmentation(img)
    assert aug.shape == (100, 100)
    assert aug.dtype == np.uint8


def test_gather_hospital_samples() -> None:
    """Verify gathering samples from temporary hospital directory structure."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        base = Path(tmp_dir)
        (base / "train" / "Normal").mkdir(parents=True)
        (base / "train" / "TB").mkdir(parents=True)
        (base / "val" / "Normal").mkdir(parents=True)

        (base / "train" / "Normal" / "img1.png").write_bytes(b"dummy")
        (base / "train" / "TB" / "img2.png").write_bytes(b"dummy")
        (base / "val" / "Normal" / "img3.png").write_bytes(b"dummy")

        samples = _gather_hospital_samples(base, ["train"], "test_hosp")
        assert len(samples) == 2
        assert all(s["hospital"] == "test_hosp" for s in samples)
        assert all(s["split"] == "train" for s in samples)


def test_build_dinov2_unfreezing() -> None:
    """Verify DINOv2 top-k unfreezing configuration."""
    model = build_dinov2_model(
        model_name="facebook/dinov2-small",
        train_top_k=2,
        device=torch.device("cpu"),
    )
    assert hasattr(model, "classifier")
    assert any(p.requires_grad for p in model.classifier.parameters())
    # Bottom layer should be frozen
    assert not any(
        p.requires_grad for p in model.dinov2.encoder.layer[0].parameters()
    )
    # Top layer should be unfrozen
    assert all(
        p.requires_grad for p in model.dinov2.encoder.layer[-1].parameters()
    )
