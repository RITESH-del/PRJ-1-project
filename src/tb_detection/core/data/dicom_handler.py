"""DICOM ingestion and preprocessing pipeline for chest radiography.

Supports reading DICOM (.dcm) files via pydicom, handling MONOCHROME1
radiologic inversion, VOI LUT and windowing transformations to produce
consistent 8-bit grayscale images, validating clinical DICOM metadata tags,
and providing automatic fallback for standard image formats (PNG/JPEG).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pydicom

try:
    from pydicom.pixels import apply_voi_lut
except ImportError:
    from pydicom.pixel_data_handlers.util import (  # type: ignore[no-redef]
        apply_voi_lut,
    )

LOGGER = logging.getLogger(__name__)

STANDARD_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
)
VALID_MODALITIES: tuple[str, ...] = ("CR", "DX")
VALID_POSITIONS: tuple[str, ...] = ("PA", "AP")
VALID_BODY_PARTS: tuple[str, ...] = ("CHEST", "THORAX")


class DICOMValidationError(ValueError):
    """Raised when DICOM clinical tags fail safety validation."""


def _apply_windowing(
    pixel_array: np.ndarray,
    center: float,
    width: float,
) -> np.ndarray:
    """Apply standard DICOM linear windowing to produce uint8 [0, 255]."""
    low = center - 0.5 - (width - 1.0) / 2.0
    high = center - 0.5 + (width - 1.0) / 2.0
    clipped = np.clip(pixel_array, low, high)
    if high > low:
        scaled = (clipped - low) / (high - low) * 255.0
    else:
        scaled = np.zeros_like(clipped)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _extract_window_params(ds: Any) -> tuple[float | None, float | None]:
    """Extract WindowCenter and WindowWidth from DICOM dataset."""
    center = ds.get("WindowCenter", None)
    width = ds.get("WindowWidth", None)
    if center is None or width is None:
        return None, None
    try:
        c_val = float(center[0] if hasattr(center, "__iter__") else center)
        w_val = float(width[0] if hasattr(width, "__iter__") else width)
        return c_val, max(w_val, 1.0)
    except (TypeError, ValueError):
        return None, None


def _rescale_pixels(pixel_array: np.ndarray, ds: Any) -> np.ndarray:
    """Apply RescaleSlope and RescaleIntercept if present."""
    slope = ds.get("RescaleSlope", None)
    intercept = ds.get("RescaleIntercept", None)
    if slope is not None and intercept is not None:
        try:
            s_val = float(slope)
            i_val = float(intercept)
            return pixel_array.astype(np.float32) * s_val + i_val
        except (TypeError, ValueError):
            pass
    return pixel_array.astype(np.float32)


def _normalize_min_max(arr: np.ndarray) -> np.ndarray:
    """Normalize numeric array to [0, 255] uint8."""
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if max_val > min_val:
        scaled = (arr - min_val) / (max_val - min_val) * 255.0
        return np.clip(scaled, 0, 255).astype(np.uint8)
    return np.zeros_like(arr, dtype=np.uint8)


def _to_2d_grayscale(pixels: np.ndarray) -> np.ndarray:
    """Ensure pixel array is single-channel 2D grayscale."""
    if pixels.ndim == 3:
        if pixels.shape[0] == 1:
            pixels = pixels[0]
        elif pixels.shape[-1] == 3:
            pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        elif pixels.shape[-1] == 1:
            pixels = pixels[..., 0]
        else:
            pixels = pixels[0]
    return pixels


def _process_dicom_pixels(ds: Any) -> np.ndarray:
    """Convert raw DICOM pixel array to 8-bit uint8 grayscale."""
    raw = _to_2d_grayscale(ds.pixel_array)
    rescaled = _rescale_pixels(raw, ds)
    center, width = _extract_window_params(ds)

    if center is not None and width is not None:
        img_8bit = _apply_windowing(rescaled, center, width)
    else:
        try:
            lut_pixels = apply_voi_lut(raw, ds)
            img_8bit = _normalize_min_max(lut_pixels)
        except Exception:
            img_8bit = _normalize_min_max(rescaled)

    photo = str(ds.get("PhotometricInterpretation", "")).strip().upper()
    if photo == "MONOCHROME1":
        img_8bit = 255 - img_8bit
    return img_8bit


def _validate_tags(
    modality: str,
    position: str,
    body_part: str,
) -> list[str]:
    """Validate DICOM clinical tags against chest X-ray constraints."""
    errors: list[str] = []
    if modality and modality not in VALID_MODALITIES:
        errors.append(
            f"Invalid Modality '{modality}': expected one of "
            f"{VALID_MODALITIES}."
        )
    if position and position not in VALID_POSITIONS:
        errors.append(
            f"Invalid PatientPosition '{position}': expected one of "
            f"{VALID_POSITIONS}."
        )
    if body_part and body_part not in VALID_BODY_PARTS:
        errors.append(
            f"Invalid BodyPartExamined '{body_part}': expected one of "
            f"{VALID_BODY_PARTS}."
        )
    return errors


TECHNICAL_DICOM_KEYS: tuple[str, ...] = (
    "source_type",
    "modality",
    "patient_position",
    "body_part_examined",
    "photometric_interpretation",
    "rows",
    "columns",
    "pixel_spacing",
    "window_center",
    "window_width",
    "is_valid_cxr",
    "validation_errors",
)


def strip_dicom_phi_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return only technical non-PII DICOM fields (strip patient & UIDs)."""
    if metadata is None:
        return None
    return {k: metadata[k] for k in TECHNICAL_DICOM_KEYS if k in metadata}


def _extract_metadata(ds: Any) -> dict[str, Any]:
    """Extract standard clinical and imaging tags from DICOM."""
    modality = str(ds.get("Modality", "")).strip().upper()
    position = str(ds.get("PatientPosition", "")).strip().upper()
    body_part = str(ds.get("BodyPartExamined", "")).strip().upper()
    photo = str(ds.get("PhotometricInterpretation", "")).strip().upper()

    pixel_spacing = None
    if "PixelSpacing" in ds and ds.PixelSpacing is not None:
        try:
            pixel_spacing = [float(x) for x in ds.PixelSpacing]
        except (TypeError, ValueError):
            pass

    center, width = _extract_window_params(ds)
    val_errors = _validate_tags(modality, position, body_part)

    return {
        "source_type": "dicom",
        "patient_id": str(ds.get("PatientID", "UNKNOWN")),
        "study_instance_uid": str(ds.get("StudyInstanceUID", "")),
        "series_instance_uid": str(ds.get("SeriesInstanceUID", "")),
        "sop_instance_uid": str(ds.get("SOPInstanceUID", "")),
        "modality": modality,
        "patient_position": position,
        "body_part_examined": body_part,
        "photometric_interpretation": photo,
        "rows": int(ds.get("Rows", 0)),
        "columns": int(ds.get("Columns", 0)),
        "pixel_spacing": pixel_spacing,
        "window_center": center,
        "window_width": width,
        "is_valid_cxr": len(val_errors) == 0,
        "validation_errors": val_errors,
    }


def _read_standard_image(
    path: Path | str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fallback reader for standard PNG/JPEG/TIFF images."""
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    img = cv2.imread(str(path_obj), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image from {path}")

    h, w = img.shape[:2]
    meta = {
        "source_type": "standard_image",
        "file_name": path_obj.name,
        "patient_id": path_obj.stem,
        "modality": "CR",
        "patient_position": "PA",
        "body_part_examined": "CHEST",
        "photometric_interpretation": "MONOCHROME2",
        "rows": h,
        "columns": w,
        "pixel_spacing": None,
        "window_center": None,
        "window_width": None,
        "is_valid_cxr": True,
        "validation_errors": [],
    }
    return img, meta


def validate_dicom_tags(
    metadata: dict[str, Any],
    strict: bool = False,
) -> list[str]:
    """Validate DICOM metadata tags and optionally raise an exception.

    Parameters
    ----------
    metadata : dict[str, Any]
        Metadata dictionary extracted from DICOM.
    strict : bool
        If True, raises DICOMValidationError on validation failure.

    Returns
    -------
    list[str]
        List of validation error messages (empty if valid).
    """
    errors = _validate_tags(
        modality=metadata.get("modality", ""),
        position=metadata.get("patient_position", ""),
        body_part=metadata.get("body_part_examined", ""),
    )
    if strict and errors:
        raise DICOMValidationError(
            f"DICOM tag validation failed: {'; '.join(errors)}"
        )
    return errors


def _try_standard_fallback(
    source: str | Path | Any,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Attempt reading from source as standard image if path exists."""
    if isinstance(source, (str, Path)) and Path(source).exists():
        try:
            return _read_standard_image(source)
        except Exception:
            return None
    return None


def read_dicom_file(
    source: str | Path | Any,
    strict_validation: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a DICOM file or standard image with format fallback.

    Parameters
    ----------
    source : str, Path, or file-like buffer
        File path or buffer to read.
    strict_validation : bool
        If True, raises DICOMValidationError if tags violate clinical CXR
        specifications.

    Returns
    -------
    tuple[np.ndarray, dict[str, Any]]
        2D uint8 grayscale image array and extracted metadata dictionary.
    """
    if isinstance(source, (str, Path)):
        path_obj = Path(source)
        if path_obj.suffix.lower() in STANDARD_EXTENSIONS:
            return _read_standard_image(path_obj)

    try:
        ds = pydicom.dcmread(source, force=True)
    except Exception as exc:
        fallback = _try_standard_fallback(source)
        if fallback is not None:
            return fallback
        raise ValueError(
            f"Failed to read DICOM source '{source}': {exc}"
        ) from exc

    if not hasattr(ds, "pixel_array"):
        fallback = _try_standard_fallback(source)
        if fallback is not None:
            return fallback
        raise ValueError("DICOM object contains no pixel data.")

    image_np = _process_dicom_pixels(ds)
    metadata = _extract_metadata(ds)

    if strict_validation and not metadata["is_valid_cxr"]:
        raise DICOMValidationError(
            "DICOM tag validation failed: "
            + "; ".join(metadata["validation_errors"])
        )
    return image_np, metadata
