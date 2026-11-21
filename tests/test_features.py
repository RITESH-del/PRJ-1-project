"""Unit tests for radiomic feature extraction module."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from tb_detection_model.features.build_features import (
    build_feature_table,
    compute_edge_features,
    compute_glcm_features,
    compute_intensity_statistics,
    compute_lung_symmetry,
    extract_xray_features,
)


@pytest.fixture
def synthetic_xray() -> np.ndarray:
    """Generate a synthetic 224x224 chest X-ray image array."""
    img = np.full((224, 224), 128, dtype=np.uint8)
    # Simulate lung fields as darker regions
    img[40:180, 30:95] = 60
    img[40:180, 125:190] = 60
    # Simulate an infiltrate lesion in right upper zone
    img[50:80, 140:170] = 160
    return img


def test_compute_intensity_statistics(synthetic_xray: np.ndarray) -> None:
    stats = compute_intensity_statistics(synthetic_xray)
    assert "mean" in stats
    assert "std" in stats
    assert "median" in stats
    assert "skewness" in stats
    assert "kurtosis" in stats
    assert "entropy" in stats
    assert 0.0 <= stats["mean"] <= 255.0
    assert stats["std"] > 0.0


def test_compute_intensity_statistics_with_mask(
    synthetic_xray: np.ndarray,
) -> None:
    mask = np.zeros_like(synthetic_xray)
    mask[40:180, 30:95] = 255
    stats = compute_intensity_statistics(synthetic_xray, mask=mask)
    assert np.isclose(stats["mean"], 60.0, atol=2.0)


def test_compute_glcm_features(synthetic_xray: np.ndarray) -> None:
    glcm = compute_glcm_features(synthetic_xray, levels=16)
    assert "glcm_contrast" in glcm
    assert "glcm_dissimilarity" in glcm
    assert "glcm_homogeneity" in glcm
    assert "glcm_energy" in glcm
    assert "glcm_correlation" in glcm
    assert glcm["glcm_contrast"] >= 0.0
    assert 0.0 <= glcm["glcm_homogeneity"] <= 1.0


def test_compute_lung_symmetry(synthetic_xray: np.ndarray) -> None:
    sym = compute_lung_symmetry(synthetic_xray)
    assert "symmetry_abs_diff" in sym
    assert "symmetry_ratio" in sym
    assert "symmetry_correlation" in sym
    assert sym["symmetry_abs_diff"] >= 0.0
    assert -1.0 <= sym["symmetry_correlation"] <= 1.0


def test_compute_edge_features(synthetic_xray: np.ndarray) -> None:
    edges = compute_edge_features(synthetic_xray)
    assert "edge_gradient_mean" in edges
    assert "edge_gradient_std" in edges
    assert "edge_laplacian_mean" in edges
    assert "edge_density" in edges
    assert edges["edge_gradient_mean"] > 0.0
    assert 0.0 <= edges["edge_density"] <= 1.0


def test_extract_xray_features_array(synthetic_xray: np.ndarray) -> None:
    feats = extract_xray_features(synthetic_xray)
    assert isinstance(feats, dict)
    assert len(feats) >= 15
    for key, val in feats.items():
        assert isinstance(val, (float, int))


def test_extract_xray_features_file(
    synthetic_xray: np.ndarray, tmp_path: Path
) -> None:
    fpath = tmp_path / "xray.png"
    cv2.imwrite(str(fpath), synthetic_xray)
    feats = extract_xray_features(fpath)
    assert feats["mean"] > 0.0


def test_build_feature_table(
    synthetic_xray: np.ndarray, tmp_path: Path
) -> None:
    processed_dir = tmp_path / "processed"
    img_dir = processed_dir / "train" / "Normal"
    img_dir.mkdir(parents=True)
    img_path = img_dir / "sample_0.png"
    cv2.imwrite(str(img_path), synthetic_xray)

    manifest_file = processed_dir / "manifest.csv"
    manifest_file.write_text(
        "filename,label,split,patient_id,source\n"
        "train/Normal/sample_0.png,Normal,train,P001,test\n",
        encoding="utf-8",
    )

    table = build_feature_table(processed_dir, limit=5)
    assert len(table) == 1
    assert table[0]["filename"] == "train/Normal/sample_0.png"
    assert table[0]["label"] == "Normal"
    assert "glcm_contrast" in table[0]
