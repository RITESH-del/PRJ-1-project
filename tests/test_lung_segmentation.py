"""Unit tests for anatomical deep lung segmentation pipeline.

Validates deep-learning U-Net architecture, apical zone preservation,
scanner artifact removal (collimators, lead markers, subdiaphragmatic gas),
robustness to dense infiltrates/cavitations, and edge-case handling.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from tb_detection_model.data.lung_segmentation import (
    AnatomicalLungSegmenter,
    DeepLungUNet,
    LungSegmentationResult,
    apply_lung_mask,
    calculate_lung_metrics,
    extract_apical_zones,
    segment_lung_fields,
)


def _create_synthetic_cxr(
    height: int = 224,
    width: int = 224,
    seed: int = 42,
) -> np.ndarray:
    """Generate synthetic radiograph with bilateral lung fields."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 180, dtype=np.uint8)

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

    noise = rng.integers(-5, 6, size=(height, width), dtype=np.int16)
    noisy = np.clip(image.astype(np.int16) + noise, 0, 255)
    return noisy.astype(np.uint8)


@pytest.fixture
def synthetic_cxr() -> np.ndarray:
    """Fixture returning deterministic synthetic radiograph."""
    return _create_synthetic_cxr(224, 224, seed=42)


def test_deeplung_unet_forward_shape() -> None:
    """Verify DeepLungUNet forward pass output shape and probability range."""
    model = DeepLungUNet(in_channels=1, out_channels=1, base_features=8)
    dummy_input = torch.randn(2, 1, 64, 64)
    output = model(dummy_input)

    assert output.shape == (2, 1, 64, 64)
    assert output.dtype == torch.float32
    assert float(output.min().item()) >= 0.0
    assert float(output.max().item()) <= 1.0


def test_deeplung_unet_backward_gradients() -> None:
    """Verify backward gradient flow in DeepLungUNet."""
    model = DeepLungUNet(in_channels=1, out_channels=1, base_features=8)
    dummy_input = torch.randn(1, 1, 64, 64)
    target = torch.ones(1, 1, 64, 64)

    output = model(dummy_input)
    loss = torch.nn.functional.binary_cross_entropy(output, target)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any()


def test_deeplung_unet_predict_mask(synthetic_cxr: np.ndarray) -> None:
    """Verify predict_mask outputs valid uint8 binary array."""
    model = DeepLungUNet(in_channels=1, out_channels=1, base_features=8)
    mask = model.predict_mask(synthetic_cxr, threshold=0.5)

    assert isinstance(mask, np.ndarray)
    assert mask.shape == synthetic_cxr.shape
    assert mask.dtype == np.uint8
    unique_vals = set(np.unique(mask))
    assert unique_vals.issubset({0, 255})


def test_deeplung_unet_checkpoint_save_and_load(tmp_path: Path) -> None:
    """Verify saving and loading weights via load_checkpoint."""
    model_orig = DeepLungUNet(
        in_channels=1, out_channels=1, base_features=8
    )
    ckpt_path = tmp_path / "unet_test.pt"
    torch.save(model_orig.state_dict(), ckpt_path)

    model_loaded = DeepLungUNet(
        in_channels=1, out_channels=1, base_features=8
    )
    model_loaded.load_checkpoint(ckpt_path)

    for p_orig, p_load in zip(
        model_orig.parameters(), model_loaded.parameters()
    ):
        assert torch.equal(p_orig, p_load)

    # Test FileNotFoundError on missing file
    with pytest.raises(FileNotFoundError):
        model_loaded.load_checkpoint(tmp_path / "non_existent.pt")


def test_segment_lung_fields_synthetic_cxr(synthetic_cxr: np.ndarray) -> None:
    """Verify standard segmentation output contract on synthetic CXR."""
    res = segment_lung_fields(synthetic_cxr)

    assert isinstance(res, LungSegmentationResult)
    assert res.mask.shape == synthetic_cxr.shape
    assert res.mask.dtype == np.uint8
    assert res.segmented_image.shape == synthetic_cxr.shape
    assert 0.10 <= res.lung_area_fraction <= 0.70
    assert 0.05 <= res.apical_area_fraction <= 0.50
    assert res.confidence_score >= 0.50
    assert res.left_lung_bbox[1] > res.left_lung_bbox[0]
    assert res.right_lung_bbox[1] > res.right_lung_bbox[0]


def test_apical_preservation_with_dense_infiltrate() -> None:
    """Verify apical preservation prevents clipping dense infiltrates."""
    img = _create_synthetic_cxr(224, 224, seed=10)
    # Simulate dense, bright tuberculous consolidation in right apex
    cv2.circle(img, (224 // 3, 224 // 3), 15, 175, -1)

    res_preserved = segment_lung_fields(img, preserve_apices=True)
    res_unpreserved = segment_lung_fields(img, preserve_apices=False)

    # Infiltrate center should be preserved in mask
    infiltrate_center_val = res_preserved.mask[224 // 3, 224 // 3]
    assert infiltrate_center_val == 255, (
        "Apical dense infiltrate was erroneously clipped!"
    )
    assert res_preserved.apical_area_fraction >= (
        res_unpreserved.apical_area_fraction
    )


def test_apical_preservation_with_cavitation() -> None:
    """Verify apical cavitations with thick walls are preserved in mask."""
    img = _create_synthetic_cxr(224, 224, seed=20)
    # Simulate thick-walled apical cavitation
    # Bright consolidative rim:
    cv2.circle(img, (2 * 224 // 3, 224 // 3), 18, 170, -1)
    # Internal dark air lucency:
    cv2.circle(img, (2 * 224 // 3, 224 // 3), 8, 40, -1)

    res = segment_lung_fields(img, preserve_apices=True)
    # Both cavity wall and cavity interior must be included
    wall_pixel = res.mask[224 // 3, 2 * 224 // 3 + 12]
    cavity_interior = res.mask[224 // 3, 2 * 224 // 3]
    assert wall_pixel == 255
    assert cavity_interior == 255


def test_scanner_artifact_removal_collimator_and_markers() -> None:
    """Verify 100% suppression of peripheral collimators and lead markers."""
    img = _create_synthetic_cxr(224, 224, seed=30)
    # 1. Collimator blade: solid black strip top 12 pixels
    img[:12, :] = 0
    # 2. Lead marker 'L' in upper-right corner outside thoracic cage
    cv2.putText(
        img,
        "L",
        (200, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        255,
        2,
    )

    res = segment_lung_fields(img, remove_artifacts=True)
    # Non-lung peripheral collimator and marker must be completely 0
    assert (res.mask[:12, :] == 0).all()
    # Upper-right corner where lead marker is drawn must be 0
    assert (res.mask[:35, 190:] == 0).all()
    assert (res.segmented_image[:12, :] == 0).all()
    assert (res.segmented_image[:35, 190:] == 0).all()
    assert res.artifacts_removed is True


def test_subdiaphragmatic_air_bubble_suppression() -> None:
    """Verify gastric air bubble (Magenblase) is excluded from lung mask."""
    img = _create_synthetic_cxr(224, 224, seed=40)
    # Simulate gastric air bubble in left lower quadrant (subdiaphragm)
    cv2.circle(img, (70, 215), 8, 45, -1)

    res = segment_lung_fields(img)
    # Subdiaphragmatic bubble pixel must be excluded (mask == 0)
    assert res.mask[215, 70] == 0


def test_apply_lung_mask() -> None:
    """Verify apply_lung_mask zeroes out background with custom fill value."""
    img = np.full((100, 100), 200, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255

    masked_0 = apply_lung_mask(img, mask, fill_value=0)
    assert masked_0[0, 0] == 0
    assert masked_0[50, 50] == 200

    masked_128 = apply_lung_mask(img, mask, fill_value=128)
    assert masked_128[0, 0] == 128
    assert masked_128[50, 50] == 200

    # 3D image test
    img_3d = np.full((100, 100, 3), 200, dtype=np.uint8)
    masked_3d = apply_lung_mask(img_3d, mask, fill_value=0)
    assert (masked_3d[0, 0] == [0, 0, 0]).all()
    assert (masked_3d[50, 50] == [200, 200, 200]).all()


def test_extract_apical_zones() -> None:
    """Verify extract_apical_zones isolates superior lung fields."""
    img = _create_synthetic_cxr(224, 224, seed=50)
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[50:180, 40:180] = 255

    apical_img, apical_mask = extract_apical_zones(
        img, mask, apical_ratio=0.30
    )
    assert apical_mask.shape == mask.shape
    # Apical mask must only contain pixels in upper portion
    cutoff = 50 + int((180 - 50) * 0.30)
    assert (apical_mask[cutoff:, :] == 0).all()
    assert (apical_mask[50:cutoff, 40:180] == 255).any()


def test_calculate_lung_metrics() -> None:
    """Verify quantitative metrics extraction."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:45] = 255  # Left lung
    mask[20:80, 55:80] = 255  # Right lung

    metrics = calculate_lung_metrics(mask)
    assert metrics["lung_area_pixels"] > 0
    assert 0.0 < metrics["lung_area_fraction"] < 1.0
    assert metrics["bilateral_symmetry"] > 0.80
    assert metrics["aspect_ratio"] > 0.0

    # Test empty mask fallback
    empty_metrics = calculate_lung_metrics(np.zeros((50, 50), dtype=np.uint8))
    assert empty_metrics["lung_area_pixels"] == 0
    assert empty_metrics["lung_area_fraction"] == 0.0


def test_edge_cases_flat_and_tiny_images() -> None:
    """Verify graceful fallback for uniform, tiny, and float images."""
    # 1. Flat image (zero variance)
    flat_img = np.full((128, 128), 120, dtype=np.uint8)
    res_flat = segment_lung_fields(flat_img)
    assert res_flat.lung_area_fraction == 1.0
    assert res_flat.confidence_score <= 0.20

    # 2. Tiny image
    tiny_img = np.full((16, 16), 100, dtype=np.uint8)
    res_tiny = segment_lung_fields(tiny_img)
    assert res_tiny.mask.shape == (16, 16)

    # 3. Float32 normalized [0.0, 1.0] image
    float_img = (_create_synthetic_cxr(128, 128) / 255.0).astype(np.float32)
    res_float = segment_lung_fields(float_img)
    assert res_float.mask.shape == (128, 128)

    # 4. Target size parameter
    res_resize = segment_lung_fields(flat_img, target_size=(64, 64))
    assert res_resize.mask.shape == (64, 64)


def test_anatomical_lung_segmenter_class(tmp_path: Path) -> None:
    """Verify AnatomicalLungSegmenter wrapper and deep weight integration."""
    segmenter = AnatomicalLungSegmenter(
        preserve_apices=True,
        remove_artifacts=True,
    )
    cxr = _create_synthetic_cxr(224, 224, seed=60)
    res = segmenter.segment(cxr)
    assert isinstance(res, LungSegmentationResult)
    assert res.confidence_score > 0.50

    # Batch segment
    batch_res = segmenter.batch_segment([cxr, cxr])
    assert len(batch_res) == 2

    # Segment tensor
    tensor_in = torch.randn(2, 1, 64, 64)
    out_tensor = segmenter.segment_tensor(tensor_in)
    assert out_tensor.shape == (2, 1, 64, 64)

    # Deep model weights initialization
    deep_unet = DeepLungUNet(in_channels=1, out_channels=1, base_features=8)
    weights_path = tmp_path / "deep_unet_weights.pt"
    torch.save(deep_unet.state_dict(), weights_path)

    deep_segmenter = AnatomicalLungSegmenter(
        model_weights=weights_path,
        device="cpu",
        preserve_apices=True,
        base_features=8,
    )
    assert deep_segmenter.deep_model is not None
    res_deep = deep_segmenter.segment(cxr)
    assert isinstance(res_deep, LungSegmentationResult)
    assert res_deep.mask.shape == cxr.shape
