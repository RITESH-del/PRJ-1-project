"""Extract statistical, texture, and structural features from X-rays."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


def compute_intensity_statistics(
    image: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute first-order statistical moments for grayscale pixel intensities.

    Args:
        image: 2D uint8 or float32 image array.
        mask: Optional binary mask where non-zero indicates region of interest.

    Returns:
        Dictionary of summary metrics (mean, std, median, skewness, etc.).
    """
    if image.ndim > 2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if mask is not None:
        pixels = image[mask > 0].astype(np.float64)
    else:
        pixels = image.flatten().astype(np.float64)

    if pixels.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "skewness": 0.0,
            "kurtosis": 0.0,
            "energy": 0.0,
            "entropy": 0.0,
        }

    mean_val = float(np.mean(pixels))
    std_val = float(np.std(pixels))
    median_val = float(np.median(pixels))
    min_val = float(np.min(pixels))
    max_val = float(np.max(pixels))

    # Skewness and Kurtosis
    if std_val > 1e-6:
        normalized = (pixels - mean_val) / std_val
        skewness = float(np.mean(normalized**3))
        kurtosis = float(np.mean(normalized**4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0

    # Energy
    energy = float(np.mean(pixels**2))

    # Shannon Entropy
    hist, _ = np.histogram(pixels, bins=32, range=(min_val, max_val + 1e-5))
    probs = hist / (hist.sum() + 1e-9)
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))

    return {
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "median": round(median_val, 4),
        "min": round(min_val, 4),
        "max": round(max_val, 4),
        "skewness": round(skewness, 4),
        "kurtosis": round(kurtosis, 4),
        "energy": round(energy, 4),
        "entropy": round(entropy, 4),
    }


def compute_glcm_features(
    image: np.ndarray,
    levels: int = 16,
) -> dict[str, float]:
    """Compute Gray-Level Co-occurrence Matrix (GLCM) texture descriptors.

    Calculates horizontal and vertical co-occurrence for quantized intensities.

    Args:
        image: 2D image array.
        levels: Number of quantized intensity bins (e.g. 16 or 32).

    Returns:
        Dictionary containing contrast, dissimilarity, homogeneity, ASM, etc.
    """
    if image.ndim > 2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    img_float = image.astype(np.float64)
    min_v, max_v = img_float.min(), img_float.max()
    rng = max_v - min_v if (max_v - min_v) > 1e-6 else 1.0
    quantized = np.clip(
        ((img_float - min_v) / rng * (levels - 1)).astype(np.int32),
        0,
        levels - 1,
    )

    h, w = quantized.shape
    glcm = np.zeros((levels, levels), dtype=np.float64)

    # Horizontal adjacency (d=1, theta=0)
    left = quantized[:, :-1].ravel()
    right = quantized[:, 1:].ravel()
    np.add.at(glcm, (left, right), 1.0)
    np.add.at(glcm, (right, left), 1.0)

    # Vertical adjacency (d=1, theta=90)
    top = quantized[:-1, :].ravel()
    bottom = quantized[1:, :].ravel()
    np.add.at(glcm, (top, bottom), 1.0)
    np.add.at(glcm, (bottom, top), 1.0)

    total_pairs = glcm.sum()
    if total_pairs == 0:
        p = np.zeros_like(glcm)
    else:
        p = glcm / total_pairs

    i_coords, j_coords = np.indices((levels, levels))
    diff = i_coords - j_coords

    contrast = float(np.sum((diff**2) * p))
    dissimilarity = float(np.sum(np.abs(diff) * p))
    homogeneity = float(np.sum(p / (1.0 + np.abs(diff))))
    asm = float(np.sum(p**2))
    energy = float(np.sqrt(asm))

    mean_i = np.sum(i_coords * p)
    mean_j = np.sum(j_coords * p)
    std_i = np.sqrt(np.sum(((i_coords - mean_i) ** 2) * p))
    std_j = np.sqrt(np.sum(((j_coords - mean_j) ** 2) * p))

    if std_i > 1e-6 and std_j > 1e-6:
        correlation = float(
            np.sum((i_coords - mean_i) * (j_coords - mean_j) * p)
            / (std_i * std_j)
        )
    else:
        correlation = 1.0

    return {
        "glcm_contrast": round(contrast, 4),
        "glcm_dissimilarity": round(dissimilarity, 4),
        "glcm_homogeneity": round(homogeneity, 4),
        "glcm_asm": round(asm, 4),
        "glcm_energy": round(energy, 4),
        "glcm_correlation": round(correlation, 4),
    }


def compute_lung_symmetry(
    image: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Measure bilateral left-right lung opacity asymmetry.

    Healthy lungs exhibit high bilateral symmetry, whereas tuberculosis
    infiltrations and apical cavities often manifest unilaterally.

    Args:
        image: 2D image array.
        mask: Optional binary lung mask.

    Returns:
        Dictionary with bilateral correlation, mean difference, and ratio.
    """
    if image.ndim > 2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    h, w = image.shape
    mid = w // 2
    left_half = image[:, :mid].astype(np.float64)
    right_half = image[:, mid:mid * 2].astype(np.float64)
    right_flipped = np.fliplr(right_half)

    left_mean = float(np.mean(left_half))
    right_mean = float(np.mean(right_half))
    abs_diff = abs(left_mean - right_mean)
    mean_ratio = left_mean / (right_mean + 1e-6)

    # Correlation between left half and flipped right half
    l_flat = left_half.ravel()
    r_flat = right_flipped.ravel()
    std_l = float(np.std(l_flat))
    std_r = float(np.std(r_flat))

    if std_l > 1e-6 and std_r > 1e-6:
        corr_mat = np.corrcoef(l_flat, r_flat)
        bilateral_corr = float(corr_mat[0, 1])
    else:
        bilateral_corr = 1.0

    return {
        "symmetry_abs_diff": round(abs_diff, 4),
        "symmetry_ratio": round(mean_ratio, 4),
        "symmetry_correlation": round(bilateral_corr, 4),
    }


def compute_edge_features(
    image: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Extract gradient and structural edge density representing lesions.

    Args:
        image: 2D image array.
        mask: Optional binary mask.

    Returns:
        Dictionary of Sobel/Laplacian gradient energy and edge density.
    """
    if image.ndim > 2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.dtype != np.uint8:
        norm_img = cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
    else:
        norm_img = image

    sobel_x = cv2.Sobel(norm_img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(norm_img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

    laplacian = np.abs(cv2.Laplacian(norm_img, cv2.CV_64F))

    if mask is not None:
        valid_pts = mask > 0
        mag_vals = magnitude[valid_pts]
        lap_vals = laplacian[valid_pts]
    else:
        mag_vals = magnitude.ravel()
        lap_vals = laplacian.ravel()

    if mag_vals.size == 0:
        return {
            "edge_gradient_mean": 0.0,
            "edge_gradient_std": 0.0,
            "edge_laplacian_mean": 0.0,
            "edge_density": 0.0,
        }

    grad_mean = float(np.mean(mag_vals))
    grad_std = float(np.std(mag_vals))
    lap_mean = float(np.mean(lap_vals))
    edge_density = float(np.mean(mag_vals > 50.0))

    return {
        "edge_gradient_mean": round(grad_mean, 4),
        "edge_gradient_std": round(grad_std, 4),
        "edge_laplacian_mean": round(lap_mean, 4),
        "edge_density": round(edge_density, 4),
    }


def extract_xray_features(
    image_or_path: np.ndarray | str | Path,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Extract combined radiomic feature vector from a chest X-ray image.

    Args:
        image_or_path: 2D/3D image array or path to image file.
        mask: Optional binary mask.

    Returns:
        Flat dictionary of extracted numerical features.
    """
    if isinstance(image_or_path, (str, Path)):
        path = Path(image_or_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Failed to read image at: {path}")
    else:
        image = image_or_path

    features: dict[str, float] = {}
    features.update(compute_intensity_statistics(image, mask=mask))
    features.update(compute_glcm_features(image))
    features.update(compute_lung_symmetry(image, mask=mask))
    features.update(compute_edge_features(image, mask=mask))
    return features


def build_feature_table(
    processed_dir: Path,
    manifest_path: Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Build tabular feature dataset from processed chest X-rays.

    Args:
        processed_dir: Root of processed dataset.
        manifest_path: Optional path to manifest.csv.
        limit: Optional maximum number of images to process.

    Returns:
        List of dictionaries with image metadata and extracted features.
    """
    mpath = manifest_path or (processed_dir / "manifest.csv")
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest not found: {mpath}")

    records: list[dict[str, Any]] = []
    with mpath.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if limit is not None and idx >= limit:
                break
            rel_path = row.get("filename", "")
            img_path = processed_dir / rel_path
            if not img_path.is_file():
                continue

            feats = extract_xray_features(img_path)
            record: dict[str, Any] = {
                "filename": rel_path,
                "label": row.get("label"),
                "split": row.get("split"),
                "patient_id": row.get("patient_id"),
            }
            record.update(feats)
            records.append(record)

    return records
