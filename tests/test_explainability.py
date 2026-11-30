"""Unit tests for Grad-CAM explainability and anatomical localization."""

from __future__ import annotations

import numpy as np
import pytest
import timm
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForImageClassification

from tb_detection_model.models.explainability import (
    CamOverlayResult,
    _resolve_quadrant_info,
    _tensor_to_display_image,
    generate_cam_overlay,
    resolve_target_layer,
)
from tb_detection_model.models.train_model import (
    DenseNet121Classifier,
    TimmClassifier,
)


class SimpleCNN(nn.Module):
    """Minimal CNN fixture for fast explainability testing."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(16, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.pool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)


def test_resolve_quadrant_info():
    """Verify radiological lung quadrant assignment from coordinates."""
    # Viewer's left (norm_x < 0.5) is patient's Right lung
    # Upper half (norm_y < 0.5) is Upper / Apical zone
    code, desc, lung, zone = _resolve_quadrant_info(0.2, 0.2)
    assert code == "RUZ"
    assert "Right Upper Zone" in desc
    assert lung == "Right"
    assert "Upper" in zone

    code, desc, lung, zone = _resolve_quadrant_info(0.2, 0.8)
    assert code == "RLZ"
    assert "Right Lower Zone" in desc
    assert lung == "Right"
    assert "Lower" in zone

    code, desc, lung, zone = _resolve_quadrant_info(0.8, 0.2)
    assert code == "LUZ"
    assert "Left Upper Zone" in desc
    assert lung == "Left"

    code, desc, lung, zone = _resolve_quadrant_info(0.8, 0.8)
    assert code == "LLZ"
    assert "Left Lower Zone" in desc
    assert lung == "Left"


def test_tensor_to_display_image():
    """Verify tensor normalization and conversion to uint8 grayscale."""
    t4 = torch.randn(1, 3, 64, 64)
    img4 = _tensor_to_display_image(t4)
    assert isinstance(img4, np.ndarray)
    assert img4.dtype == np.uint8
    assert img4.shape == (64, 64)

    t3 = torch.randn(3, 32, 32)
    img3 = _tensor_to_display_image(t3)
    assert img3.shape == (32, 32)
    assert img3.dtype == np.uint8

    t2 = torch.zeros(16, 16)
    img2 = _tensor_to_display_image(t2)
    assert img2.shape == (16, 16)
    assert img2.dtype == np.uint8


def test_resolve_target_layer_auto():
    """Verify automatic target layer detection across architectures."""
    dense = DenseNet121Classifier(pretrained=False)
    layer_d, arch_d = resolve_target_layer(dense)
    assert arch_d == "cnn"
    assert isinstance(layer_d, nn.BatchNorm2d)

    convn = TimmClassifier("convnext_tiny", pretrained=False)
    layer_c, arch_c = resolve_target_layer(convn)
    assert arch_c == "cnn"
    assert "Stage" in type(layer_c).__name__

    cfg = AutoConfig.from_pretrained("facebook/dinov2-small")
    cfg.num_labels = 2
    dino = AutoModelForImageClassification.from_config(cfg)
    layer_v, arch_v = resolve_target_layer(dino)
    assert arch_v == "vit"
    assert "Layer" in type(layer_v).__name__

    simple = SimpleCNN()
    layer_s, arch_s = resolve_target_layer(simple)
    assert arch_s == "cnn"
    assert isinstance(layer_s, nn.Conv2d)


def test_resolve_target_layer_invalid():
    """Verify error when no convolutional or transformer layers exist."""
    class LinearOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)

    with pytest.raises(ValueError, match="Could not automatically detect"):
        resolve_target_layer(LinearOnly())


def test_generate_cam_overlay_simple_cnn():
    """Verify Grad-CAM overlay and metadata on generic PyTorch model."""
    model = SimpleCNN()
    x = torch.randn(1, 3, 64, 64)

    result = generate_cam_overlay(model, x, target_class=1)
    assert isinstance(result, CamOverlayResult)

    # Test unpacking
    overlay, metadata = result
    assert isinstance(overlay, np.ndarray)
    assert overlay.dtype == np.uint8
    assert overlay.shape == (64, 64, 3)

    assert "peak_coordinates" in metadata
    assert "anatomical_quadrant" in metadata
    assert "quadrant_code" in metadata
    assert metadata["quadrant_code"] in {"RUZ", "RLZ", "LUZ", "LLZ"}
    assert "quadrant_energies" in metadata
    assert "tb_probability" in metadata
    assert 0.0 <= metadata["tb_probability"] <= 1.0


def test_generate_cam_overlay_densenet():
    """Verify Grad-CAM overlay generation for DenseNet121."""
    model = DenseNet121Classifier(pretrained=False)
    x = torch.randn(1, 3, 224, 224)

    overlay, meta = generate_cam_overlay(model, x, target_class=1)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8
    assert meta["target_class"] == 1
    assert meta["target_label"] == "TB"
    assert meta["quadrant_code"] in {"RUZ", "RLZ", "LUZ", "LLZ"}


def test_generate_cam_overlay_convnext():
    """Verify Grad-CAM overlay generation for ConvNeXt."""
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=2)
    x = torch.randn(1, 3, 224, 224)

    overlay, meta = generate_cam_overlay(model, x, target_class=1)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8
    assert meta["quadrant_code"] in {"RUZ", "RLZ", "LUZ", "LLZ"}


def test_generate_cam_overlay_dinov2():
    """Verify Grad-CAM overlay generation for DINOv2 Vision Transformer."""
    cfg = AutoConfig.from_pretrained("facebook/dinov2-small")
    cfg.num_labels = 2
    model = AutoModelForImageClassification.from_config(cfg)
    x = torch.randn(1, 3, 224, 224)

    overlay, meta = generate_cam_overlay(model, x, target_class=1)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8
    assert meta["quadrant_code"] in {"RUZ", "RLZ", "LUZ", "LLZ"}
    assert meta["peak_coordinates"][0] < 224
    assert meta["peak_coordinates"][1] < 224
