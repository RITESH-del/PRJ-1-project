"""Tests for automated Image Quality Assurance (IQA)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from tb_detection_model.data.quality_check import (
    ImageQualityAssurance,
    QualityCheckResult,
    check_image_quality,
)


@pytest.fixture
def synthetic_valid_xray() -> np.ndarray:
    """Create a synthetic chest radiograph with plausible contrast."""
    img = np.full((256, 256), 40, dtype=np.uint8)
    # Draw thoracic cage / ribs (lighter)
    cv2.ellipse(img, (128, 140), (100, 110), 0, 0, 360, 140, -1)
    # Draw left and right lung fields (darker)
    cv2.ellipse(img, (85, 120), (35, 70), 0, 0, 360, 60, -1)
    cv2.ellipse(img, (171, 120), (35, 70), 0, 0, 360, 60, -1)
    # Add subtle spine/mediastinum
    cv2.rectangle(img, (120, 40), (136, 240), 160, -1)
    return img


def test_valid_radiograph_passes_iqa(
    synthetic_valid_xray: np.ndarray,
) -> None:
    """Verify that a standard synthetic radiograph passes all QA checks."""
    iqa = ImageQualityAssurance()
    result = iqa.check_quality(synthetic_valid_xray)

    assert isinstance(result, QualityCheckResult)
    assert result.passed is True
    assert result.error_code == "OK"
    assert "passed" in result.message.lower()
    assert "contrast_std" in result.details
    assert "aspect_ratio" in result.details
    assert "lung_coverage" in result.details


def test_low_contrast_failure() -> None:
    """Verify that a flat, uniform image triggers ERR_LOW_CONTRAST."""
    # Completely uniform gray image has std=0
    flat_img = np.full((256, 256), 128, dtype=np.uint8)
    iqa = ImageQualityAssurance(min_contrast_std=12.0)
    result = iqa.check_quality(flat_img)

    assert result.passed is False
    assert result.error_code == "ERR_LOW_CONTRAST"
    assert result.details["contrast_std"] < 12.0


def test_invalid_aspect_ratio_failure() -> None:
    """Verify extreme aspect ratios trigger ERR_INVALID_ASPECT_RATIO."""
    # Ultra-wide image: 500w x 100h (aspect ratio = 5.0)
    wide_img = np.full((100, 500), 120, dtype=np.uint8)
    # Add noise so it doesn't fail on contrast
    wide_img[::2, ::2] = 200
    iqa = ImageQualityAssurance(max_aspect_ratio=2.20)
    result = iqa.check_quality(wide_img)

    assert result.passed is False
    assert result.error_code == "ERR_INVALID_ASPECT_RATIO"
    assert result.details["aspect_ratio"] > 2.20

    # Ultra-tall image: 100w x 500h (aspect ratio = 0.20)
    tall_img = np.full((500, 100), 120, dtype=np.uint8)
    tall_img[::2, ::2] = 200
    result_tall = iqa.check_quality(tall_img)

    assert result_tall.passed is False
    assert result_tall.error_code == "ERR_INVALID_ASPECT_RATIO"
    assert result_tall.details["aspect_ratio"] < 0.45


def test_underexposure_failure() -> None:
    """Verify excessive zero-clipping triggers ERR_UNDEREXPOSURE."""
    # 70% of pixels at 0 (pitch black)
    dark_img = np.full((200, 200), 0, dtype=np.uint8)
    dark_img[:60, :] = 180  # some bright pixels to maintain std
    iqa = ImageQualityAssurance(max_underexposure_fraction=0.40)
    result = iqa.check_quality(dark_img)

    assert result.passed is False
    assert result.error_code == "ERR_UNDEREXPOSURE"
    assert result.details["underexposure_fraction"] > 0.40


def test_overexposure_failure() -> None:
    """Verify excessive saturated pixels trigger ERR_OVEREXPOSURE."""
    # 60% of pixels at 255 (completely blown out)
    blown_img = np.full((200, 200), 255, dtype=np.uint8)
    blown_img[:80, :] = 50  # some dark pixels to maintain std
    iqa = ImageQualityAssurance(max_overexposure_fraction=0.25)
    result = iqa.check_quality(blown_img)

    assert result.passed is False
    assert result.error_code == "ERR_OVEREXPOSURE"
    assert result.details["overexposure_fraction"] > 0.25


def test_invalid_input_shape() -> None:
    """Verify empty or tiny inputs trigger ERR_INVALID_SHAPE."""
    iqa = ImageQualityAssurance()

    empty_arr = np.array([], dtype=np.uint8)
    assert iqa.check_quality(empty_arr).error_code == "ERR_INVALID_SHAPE"

    tiny_arr = np.full((16, 16), 128, dtype=np.uint8)
    assert iqa.check_quality(tiny_arr).error_code == "ERR_INVALID_SHAPE"


def test_3channel_and_float_support(
    synthetic_valid_xray: np.ndarray,
) -> None:
    """Verify 3-channel RGB and float [0, 1] images are properly processed."""
    # 3-channel BGR
    bgr_img = cv2.cvtColor(synthetic_valid_xray, cv2.COLOR_GRAY2BGR)
    res_bgr = check_image_quality(bgr_img)
    assert res_bgr.passed is True

    # Float in [0.0, 1.0]
    float_img = synthetic_valid_xray.astype(np.float32) / 255.0
    res_float = check_image_quality(float_img)
    assert res_float.passed is True
