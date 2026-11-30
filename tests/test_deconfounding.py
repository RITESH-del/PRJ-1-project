"""Automated unit tests for deconfounded preprocessing pipeline.

Validates that deconfound_preprocess enforces strict anatomical lung isolation,
per-image Z-scoring normalization, proper tensor dimensions, and robust
data augmentations.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from scripts.train_and_eval_deconfounded_loho import deconfound_preprocess
from tb_detection_model.data.make_dataset import generate_lung_mask


def _create_synthetic_radiograph(
    height: int = 224, width: int = 224, seed: int = 42
) -> np.ndarray:
    """Generate synthetic chest radiograph with dark bilateral lung fields."""
    rng = np.random.default_rng(seed)
    # Bright background representing chest wall, mediastinum, subdiaphragm
    image = np.full((height, width), 200, dtype=np.uint8)

    # Draw anatomical bilateral lung fields (darker air-filled cavities)
    # Left lung ellipse
    cv2.ellipse(
        image,
        (width // 3, height // 2),
        (width // 6, height // 3),
        0,
        0,
        360,
        45,
        -1,
    )
    # Right lung ellipse
    cv2.ellipse(
        image,
        (2 * width // 3, height // 2),
        (width // 6, height // 3),
        0,
        0,
        360,
        45,
        -1,
    )

    # Add realistic pulmonary parenchymal noise and texture
    noise = rng.integers(-8, 9, size=(height, width), dtype=np.int16)
    noisy_img = np.clip(image.astype(np.int16) + noise, 0, 255)
    return noisy_img.astype(np.uint8)


def _compute_expected_dilated_mask(
    image: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """Compute exact dilated anatomical mask matching deconfound logic."""
    if image.shape[:2] != target_size:
        image = cv2.resize(
            image,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_AREA,
        )
    h, w = image.shape[:2]
    mask = generate_lung_mask(image)
    k_size = max(3, int(min(h, w) * 0.02))
    k_size = k_size if k_size % 2 == 1 else k_size + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    return cv2.dilate(mask, kernel, iterations=1)


@pytest.fixture
def synthetic_cxr() -> np.ndarray:
    """Provide deterministic synthetic chest radiograph fixture."""
    return _create_synthetic_radiograph(224, 224, seed=42)


def test_non_lung_pixels_strictly_zero(synthetic_cxr: np.ndarray) -> None:
    """Verify non-lung pixels are strictly 0.0 across all 3 channels."""
    target_size = (224, 224)
    tensor = deconfound_preprocess(
        synthetic_cxr, target_size=target_size, augment=False
    )
    mask = _compute_expected_dilated_mask(synthetic_cxr, target_size)

    non_lung_idx = np.where(mask == 0)
    num_non_lung = len(non_lung_idx[0])
    # Ensure test fixture contains substantial non-lung background
    assert num_non_lung > 500

    mask_t = torch.from_numpy(mask)
    non_lung_mask = mask_t == 0

    # Test all 3 channels collectively
    assert torch.equal(
        tensor[:, non_lung_mask],
        torch.zeros_like(tensor[:, non_lung_mask]),
    )

    # Test each channel individually
    for c in range(3):
        channel_non_lung = tensor[c, non_lung_mask]
        assert (channel_non_lung == 0.0).all().item()
        assert float(channel_non_lung.abs().max().item()) == 0.0


def test_lung_pixels_mean_and_std_normalized(
    synthetic_cxr: np.ndarray,
) -> None:
    """Verify isolated lung pixels have mean ~0.0 and std ~1.0."""
    target_size = (224, 224)
    tensor = deconfound_preprocess(
        synthetic_cxr, target_size=target_size, augment=False
    )
    mask = _compute_expected_dilated_mask(synthetic_cxr, target_size)
    mask_t = torch.from_numpy(mask)
    lung_mask = mask_t > 0

    # Ensure sufficient lung pixels exist for meaningful statistics
    num_lung = int(lung_mask.sum().item())
    assert num_lung > 1000

    # Test each of the 3 channels:
    # Ch 0: Raw Z-score normalized lung parenchyma
    # Ch 1: High-pass edge residual edge map
    # Ch 2: CLAHE enhanced local contrast
    for c in range(3):
        lung_vals = tensor[c, lung_mask]
        mean_val = float(lung_vals.mean().item())
        std_val = float(lung_vals.std(unbiased=False).item())

        # Lung pixels must have mean ~0.0 (tolerance 1e-3)
        assert abs(mean_val) < 1e-3, (
            f"Channel {c} lung mean {mean_val} is not close to 0.0"
        )
        # Lung pixels must have std ~1.0 (tolerance 1e-3)
        assert abs(std_val - 1.0) < 1e-3, (
            f"Channel {c} lung std {std_val} is not close to 1.0"
        )


@pytest.mark.parametrize(
    ("target_size", "expected_shape"),
    [
        ((224, 224), (3, 224, 224)),
        ((192, 192), (3, 192, 192)),
        ((256, 192), (3, 256, 192)),
        ((518, 518), (3, 518, 518)),
    ],
)
def test_deconfound_preprocess_shape(
    synthetic_cxr: np.ndarray,
    target_size: tuple[int, int],
    expected_shape: tuple[int, int, int],
) -> None:
    """Verify output tensor shape is strictly (3, H, W)."""
    tensor = deconfound_preprocess(
        synthetic_cxr, target_size=target_size, augment=False
    )
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == expected_shape
    assert tensor.dtype == torch.float32


def test_deconfound_preprocess_input_resizing() -> None:
    """Verify arbitrary input dimensions are resized to target shape."""
    arbitrary_image = _create_synthetic_radiograph(320, 400, seed=99)
    target_size = (224, 224)
    tensor = deconfound_preprocess(
        arbitrary_image, target_size=target_size, augment=False
    )
    assert tensor.shape == (3, 224, 224)


def test_deconfound_preprocess_augmentations(
    synthetic_cxr: np.ndarray,
) -> None:
    """Verify stochastic augmentations execute without error."""
    target_size = (224, 224)
    # Run across multiple iterations to exercise all stochastic branches:
    # flips, affine rotation/scale, gamma correction, brightness/contrast
    for i in range(25):
        augmented = deconfound_preprocess(
            synthetic_cxr, target_size=target_size, augment=True
        )
        assert isinstance(augmented, torch.Tensor)
        assert augmented.shape == (3, 224, 224), (
            f"Iteration {i} yielded unexpected shape {augmented.shape}"
        )
        assert augmented.dtype == torch.float32
        assert not torch.isnan(augmented).any(), (
            f"Iteration {i} generated NaN values"
        )
        assert not torch.isinf(augmented).any(), (
            f"Iteration {i} generated Inf values"
        )


def test_deconfound_fallback_handling() -> None:
    """Verify uniform and tiny images fallback gracefully without crash."""
    # Uniform image triggers fallback mask and fallback lung pixel stats
    uniform_img = np.full((224, 224), 128, dtype=np.uint8)
    tensor = deconfound_preprocess(
        uniform_img, target_size=(224, 224), augment=False
    )
    assert tensor.shape == (3, 224, 224)
    assert not torch.isnan(tensor).any()
    assert not torch.isinf(tensor).any()

    # Small image (below 20x20) resized to target_size
    tiny_img = np.full((16, 16), 100, dtype=np.uint8)
    tiny_tensor = deconfound_preprocess(
        tiny_img, target_size=(224, 224), augment=False
    )
    assert tiny_tensor.shape == (3, 224, 224)


def test_deconfound_preprocess_real_image_if_present() -> None:
    """Verify pipeline on an actual dataset image if present in data/."""
    sample_paths = list(Path("data/processed").glob("**/*.png"))
    if not sample_paths:
        pytest.skip("No processed real images found in data/processed")

    real_img = cv2.imread(str(sample_paths[0]), cv2.IMREAD_GRAYSCALE)
    if real_img is None:
        pytest.skip(f"Failed to read image at {sample_paths[0]}")

    tensor = deconfound_preprocess(
        real_img, target_size=(224, 224), augment=False
    )
    assert tensor.shape == (3, 224, 224)
    assert not torch.isnan(tensor).any()
