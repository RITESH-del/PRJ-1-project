"""Automated Image Quality Assurance (IQA) for chest radiographs.

Validates clinical acceptability of incoming chest radiographs before model
inference:
- Minimum image contrast & dynamic range
- Thoracic anatomical aspect ratio
- Lung field segmentation coverage
- Exposure extremes (underexposure dark-clipping & overexposure saturation)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from tb_detection_model.data.make_dataset import generate_lung_mask


@dataclass
class QualityCheckResult:
    """Quality assurance assessment result for chest radiographs.

    Parameters
    ----------
    passed : bool
        True if the image meets all quality assurance standards.
    error_code : str
        Machine-readable diagnostic code ('OK', 'ERR_LOW_CONTRAST', etc.).
    message : str
        Clinical explanation of the assessment result.
    details : dict[str, Any]
        Quantitative metrics measured during assessment.
    """

    passed: bool
    error_code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def _to_2d(image: np.ndarray) -> np.ndarray | None:
    """Ensure array is 2-dimensional grayscale."""
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        return None
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape[2] == 1:
        return image[:, :, 0]
    return image[0] if image.shape[0] == 1 else image[:, :, 0]


def _to_uint8(img_2d: np.ndarray) -> np.ndarray:
    """Convert 2D numeric array to uint8 [0, 255]."""
    if np.issubdtype(img_2d.dtype, np.floating):
        max_val = float(np.max(img_2d)) if img_2d.size else 1.0
        if max_val <= 1.0:
            return (np.clip(img_2d, 0.0, 1.0) * 255.0).astype(np.uint8)
        return np.clip(img_2d, 0.0, 255.0).astype(np.uint8)
    if img_2d.dtype != np.uint8:
        return np.clip(img_2d, 0, 255).astype(np.uint8)
    return img_2d


class ImageQualityAssurance:
    """Quality assurance engine for automated clinical chest radiography."""

    def __init__(
        self,
        min_contrast_std: float = 12.0,
        min_dynamic_range: float = 25.0,
        min_aspect_ratio: float = 0.45,
        max_aspect_ratio: float = 2.20,
        min_lung_coverage: float = 0.08,
        max_lung_coverage: float = 0.85,
        max_underexposure_fraction: float = 0.40,
        max_overexposure_fraction: float = 0.25,
    ) -> None:
        self.min_contrast_std = min_contrast_std
        self.min_dynamic_range = min_dynamic_range
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_lung_coverage = min_lung_coverage
        self.max_lung_coverage = max_lung_coverage
        self.max_underexposure_fraction = max_underexposure_fraction
        self.max_overexposure_fraction = max_overexposure_fraction

    def _prepare_image(
        self,
        image: np.ndarray,
    ) -> tuple[np.ndarray | None, QualityCheckResult | None]:
        """Validate input type and convert to 2D uint8 grayscale."""
        if not isinstance(image, np.ndarray) or image.size == 0:
            return None, QualityCheckResult(
                passed=False,
                error_code="ERR_INVALID_SHAPE",
                message="Input image is empty or not a valid numpy array.",
            )

        img_2d = _to_2d(image)
        if img_2d is None:
            return None, QualityCheckResult(
                passed=False,
                error_code="ERR_INVALID_SHAPE",
                message=f"Invalid array dimension {image.ndim}: expected 2D.",
            )

        h, w = img_2d.shape[:2]
        if min(h, w) < 32:
            return None, QualityCheckResult(
                passed=False,
                error_code="ERR_INVALID_SHAPE",
                message=(
                    f"Image dimensions ({h}x{w}) are below minimum (32x32)."
                ),
                details={"height": h, "width": w},
            )

        return _to_uint8(img_2d), None

    def _check_contrast(
        self,
        img_2d: np.ndarray,
    ) -> tuple[bool, str, str, dict[str, float]]:
        """Validate image standard deviation and dynamic range."""
        std = float(np.std(img_2d))
        p5, p95 = np.percentile(img_2d, [5, 95])
        dyn_range = float(p95 - p5)
        details = {
            "contrast_std": round(std, 2),
            "dynamic_range": round(dyn_range, 2),
        }

        if std < self.min_contrast_std:
            return (
                False,
                "ERR_LOW_CONTRAST",
                f"Image contrast is too low: standard deviation {std:.1f} "
                f"< minimum {self.min_contrast_std:.1f}.",
                details,
            )
        if dyn_range < self.min_dynamic_range:
            return (
                False,
                "ERR_LOW_CONTRAST",
                f"Narrow dynamic range: 90% percentile span {dyn_range:.1f} "
                f"< minimum {self.min_dynamic_range:.1f}.",
                details,
            )
        return True, "OK", "", details

    def _check_aspect_ratio(
        self,
        img_2d: np.ndarray,
    ) -> tuple[bool, str, str, dict[str, float]]:
        """Validate thoracic anatomical aspect ratio."""
        h, w = img_2d.shape[:2]
        aspect = float(w) / float(h)
        details = {
            "aspect_ratio": round(aspect, 3),
            "height": float(h),
            "width": float(w),
        }

        if aspect < self.min_aspect_ratio or aspect > self.max_aspect_ratio:
            return (
                False,
                "ERR_INVALID_ASPECT_RATIO",
                f"Aspect ratio {aspect:.2f} is outside acceptable thoracic "
                f"bounds [{self.min_aspect_ratio}, {self.max_aspect_ratio}].",
                details,
            )
        return True, "OK", "", details

    def _check_exposure(
        self,
        img_2d: np.ndarray,
    ) -> tuple[bool, str, str, dict[str, float]]:
        """Check for underexposure clipping or overexposure saturation."""
        under_frac = (
            float(np.count_nonzero(img_2d <= 5)) / float(img_2d.size)
        )
        over_frac = (
            float(np.count_nonzero(img_2d >= 250)) / float(img_2d.size)
        )
        details = {
            "underexposure_fraction": round(under_frac, 4),
            "overexposure_fraction": round(over_frac, 4),
        }

        if under_frac > self.max_underexposure_fraction:
            return (
                False,
                "ERR_UNDEREXPOSURE",
                f"Severe underexposure: {under_frac*100:.1f}% dark pixels "
                f"exceed threshold "
                f"({self.max_underexposure_fraction*100:.1f}%).",
                details,
            )
        if over_frac > self.max_overexposure_fraction:
            return (
                False,
                "ERR_OVEREXPOSURE",
                f"Severe overexposure saturation: {over_frac*100:.1f}% "
                f"saturated pixels exceed threshold "
                f"({self.max_overexposure_fraction*100:.1f}%).",
                details,
            )
        return True, "OK", "", details

    def _check_lung_coverage(
        self,
        img_2d: np.ndarray,
    ) -> tuple[bool, str, str, dict[str, float]]:
        """Validate segmented lung field coverage."""
        mask = generate_lung_mask(img_2d)
        coverage = float(np.count_nonzero(mask)) / float(mask.size)
        details = {"lung_coverage": round(coverage, 4)}

        if coverage < self.min_lung_coverage:
            return (
                False,
                "ERR_LUNG_COVERAGE",
                f"Insufficient lung field coverage: {coverage*100:.1f}% "
                f"< minimum {self.min_lung_coverage*100:.1f}%.",
                details,
            )
        if coverage > self.max_lung_coverage:
            return (
                False,
                "ERR_LUNG_COVERAGE",
                f"Excessive lung field coverage: {coverage*100:.1f}% "
                f"> maximum {self.max_lung_coverage*100:.1f}%.",
                details,
            )
        return True, "OK", "", details

    def check_quality(self, image: np.ndarray) -> QualityCheckResult:
        """Execute all quality assurance checks on an input image.

        Parameters
        ----------
        image : np.ndarray
            Single-channel or multi-channel chest radiograph.

        Returns
        -------
        QualityCheckResult
            Structured result containing pass/fail, error code, and metrics.
        """
        img_2d, err_res = self._prepare_image(image)
        if err_res is not None or img_2d is None:
            return err_res  # type: ignore[return-value]

        all_details: dict[str, Any] = {}

        # 1. Contrast & dynamic range
        ok_c, code_c, msg_c, det_c = self._check_contrast(img_2d)
        all_details.update(det_c)
        if not ok_c:
            return QualityCheckResult(
                passed=False,
                error_code=code_c,
                message=msg_c,
                details=all_details,
            )

        # 2. Aspect ratio
        ok_a, code_a, msg_a, det_a = self._check_aspect_ratio(img_2d)
        all_details.update(det_a)
        if not ok_a:
            return QualityCheckResult(
                passed=False,
                error_code=code_a,
                message=msg_a,
                details=all_details,
            )

        # 3. Exposure extremes
        ok_e, code_e, msg_e, det_e = self._check_exposure(img_2d)
        all_details.update(det_e)
        if not ok_e:
            return QualityCheckResult(
                passed=False,
                error_code=code_e,
                message=msg_e,
                details=all_details,
            )

        # 4. Lung field coverage
        ok_l, code_l, msg_l, det_l = self._check_lung_coverage(img_2d)
        all_details.update(det_l)
        if not ok_l:
            return QualityCheckResult(
                passed=False,
                error_code=code_l,
                message=msg_l,
                details=all_details,
            )

        return QualityCheckResult(
            passed=True,
            error_code="OK",
            message="Image passed all quality assurance checks.",
            details=all_details,
        )


def check_image_quality(
    image: np.ndarray,
    iqa: ImageQualityAssurance | None = None,
) -> QualityCheckResult:
    """Convenience helper to evaluate chest radiograph quality.

    Parameters
    ----------
    image : np.ndarray
        Input chest radiograph array.
    iqa : ImageQualityAssurance, optional
        Pre-configured IQA instance, or None to use default parameters.

    Returns
    -------
    QualityCheckResult
        Quality assessment outcome.
    """
    engine = iqa or ImageQualityAssurance()
    return engine.check_quality(image)
