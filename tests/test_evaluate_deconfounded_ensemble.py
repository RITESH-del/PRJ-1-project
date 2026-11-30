"""Unit tests for evaluate_deconfounded_ensemble module."""

from __future__ import annotations

import numpy as np
import torch

from scripts.evaluate_deconfounded_ensemble import (
    _adjust_scale_for_model,
    _normalize_lung_channel,
    blend_model_predictions,
    compute_metrics_at_tau,
    deconfound_preprocess,
    extract_discordant_samples,
    sweep_optimal_thresholds,
)


def test_normalize_lung_channel():
    """Verify that unmasked pixels are zeroed and lung pixels normalized."""
    channel = np.full((50, 50), 100, dtype=np.uint8)
    channel[10:40, 10:40] = 180
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:40, 10:40] = 255

    norm = _normalize_lung_channel(channel, mask)
    assert norm.shape == (50, 50)
    assert np.all(norm[mask == 0] == 0.0)
    assert np.isclose(float(np.mean(norm[mask > 0])), 0.0, atol=1e-3)


def test_deconfound_preprocess_shape():
    """Verify 3-channel tensor output with expected spatial dimensions."""
    img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    tensor = deconfound_preprocess(img, target_size=(64, 64))

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == torch.float32


def test_adjust_scale_for_vit():
    """Verify that ViT scales are rounded to multiples of patch size (14)."""
    class MockViT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dinov2 = torch.nn.Identity()

    class MockCNN(torch.nn.Module):
        pass

    vit = MockViT()
    cnn = MockCNN()

    assert _adjust_scale_for_model(vit, 224) == 224
    assert _adjust_scale_for_model(vit, 256) == 252  # 18 * 14 = 252
    assert _adjust_scale_for_model(cnn, 256) == 256


def test_blend_model_predictions_mean():
    """Verify linear weighted probability blending."""
    p1 = np.array([0.2, 0.8, 0.4])
    p2 = np.array([0.4, 0.6, 0.8])
    probs = {"m1": p1, "m2": p2}

    blended_equal = blend_model_predictions(probs, weights=None, method="mean")
    np.testing.assert_allclose(blended_equal, [0.3, 0.7, 0.6])

    blended_weighted = blend_model_predictions(
        probs, weights=[0.25, 0.75], method="mean"
    )
    np.testing.assert_allclose(blended_weighted, [0.35, 0.65, 0.70])


def test_blend_model_predictions_rank():
    """Verify rank-averaged probability blending."""
    p1 = np.array([0.1, 0.9, 0.5])
    p2 = np.array([0.2, 0.8, 0.4])
    probs = {"m1": p1, "m2": p2}

    blended_rank = blend_model_predictions(probs, method="rank")
    assert len(blended_rank) == 3
    assert blended_rank[0] < blended_rank[2] < blended_rank[1]


def test_compute_metrics_at_tau():
    """Verify metric calculations for confusion matrix and clinical rates."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])

    metrics = compute_metrics_at_tau(y_true, y_prob, tau=0.5)
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["sensitivity"] == 0.5
    assert metrics["specificity"] == 0.5


def test_sweep_optimal_thresholds():
    """Verify search for peak accuracy, Youden's J, and WHO triage points."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.15, 0.25, 0.35, 0.85, 0.95])

    res = sweep_optimal_thresholds(y_true, y_prob)
    assert "standard_0_50" in res
    assert "peak_accuracy" in res
    assert "peak_f1" in res
    assert "youden_index" in res
    assert "who_tpp_triage" in res
    assert res["peak_accuracy"]["accuracy"] == 1.0


def test_extract_discordant_samples():
    """Verify identification of false negatives and false positives."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])
    paths = ["norm_1.png", "norm_2.png", "tb_1.png", "tb_2.png"]

    disc = extract_discordant_samples(y_true, y_prob, paths, tau=0.5)
    assert len(disc["top_false_positives"]) == 1
    assert disc["top_false_positives"][0]["file"] == "norm_2.png"
    assert len(disc["top_false_negatives"]) == 1
    assert disc["top_false_negatives"][0]["file"] == "tb_1.png"
