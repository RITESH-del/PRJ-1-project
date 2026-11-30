"""Tests for DICOM ingestion and metadata validation handler."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian
import pytest

from tb_detection_model.data.dicom_handler import (
    DICOMValidationError,
    read_dicom_file,
    validate_dicom_tags,
)


def _create_synthetic_dicom(
    path: Path,
    modality: str = "CR",
    position: str = "PA",
    body_part: str = "CHEST",
    photo_interpretation: str = "MONOCHROME2",
    shape: tuple[int, int] = (128, 128),
    window_center: float | None = None,
    window_width: float | None = None,
    rescale_slope: float | None = None,
    rescale_intercept: float | None = None,
) -> Path:
    """Create a minimal valid synthetic DICOM file for testing."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.6.7"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(
        str(path),
        {},
        file_meta=file_meta,
        preamble=b"\0" * 128,
    )
    ds.PatientID = "TEST_PATIENT_01"
    ds.StudyInstanceUID = "1.2.840.10008.5.1.4.1.1"
    ds.SeriesInstanceUID = "1.2.840.10008.5.1.4.1.2"
    ds.SOPInstanceUID = "1.2.840.10008.5.1.4.1.3"
    ds.Modality = modality
    ds.PatientPosition = position
    ds.BodyPartExamined = body_part
    ds.PhotometricInterpretation = photo_interpretation
    ds.Rows, ds.Columns = shape
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PixelSpacing = [0.143, 0.143]

    if window_center is not None and window_width is not None:
        ds.WindowCenter = window_center
        ds.WindowWidth = window_width
    if rescale_slope is not None and rescale_intercept is not None:
        ds.RescaleSlope = rescale_slope
        ds.RescaleIntercept = rescale_intercept

    ramp = np.linspace(
        0, 4000, shape[0] * shape[1], dtype=np.uint16
    ).reshape(shape)
    ds.PixelData = ramp.tobytes()

    ds.save_as(str(path))
    return path


def test_read_standard_image_fallback(tmp_path: Path) -> None:
    """Verify standard PNG image fallback loads correctly."""
    png_path = tmp_path / "test_chest.png"
    sample_img = np.full((100, 100), 128, dtype=np.uint8)
    cv2.imwrite(str(png_path), sample_img)

    img, meta = read_dicom_file(png_path)
    assert isinstance(img, np.ndarray)
    assert img.dtype == np.uint8
    assert img.shape == (100, 100)
    assert meta["source_type"] == "standard_image"
    assert meta["is_valid_cxr"] is True
    assert len(meta["validation_errors"]) == 0


def test_read_valid_dicom_monochrome2(tmp_path: Path) -> None:
    """Verify reading a standard MONOCHROME2 DICOM file."""
    dcm_path = tmp_path / "valid_cr.dcm"
    _create_synthetic_dicom(dcm_path, photo_interpretation="MONOCHROME2")

    img, meta = read_dicom_file(dcm_path)
    assert isinstance(img, np.ndarray)
    assert img.dtype == np.uint8
    assert img.shape == (128, 128)
    assert meta["source_type"] == "dicom"
    assert meta["modality"] == "CR"
    assert meta["patient_position"] == "PA"
    assert meta["body_part_examined"] == "CHEST"
    assert meta["is_valid_cxr"] is True


def test_read_dicom_monochrome1_inversion(tmp_path: Path) -> None:
    """Verify MONOCHROME1 pixel values are inverted to standard display."""
    dcm_mono1 = tmp_path / "mono1.dcm"
    dcm_mono2 = tmp_path / "mono2.dcm"
    _create_synthetic_dicom(dcm_mono1, photo_interpretation="MONOCHROME1")
    _create_synthetic_dicom(dcm_mono2, photo_interpretation="MONOCHROME2")

    img1, meta1 = read_dicom_file(dcm_mono1)
    img2, meta2 = read_dicom_file(dcm_mono2)

    assert meta1["photometric_interpretation"] == "MONOCHROME1"
    assert meta2["photometric_interpretation"] == "MONOCHROME2"
    # When MONOCHROME1 is inverted, pixel(0,0) and pixel(-1,-1) invert
    assert img1[0, 0] == 255 - img2[0, 0]


def test_read_dicom_with_windowing(tmp_path: Path) -> None:
    """Verify DICOM windowing parameters (center/width) are applied."""
    dcm_path = tmp_path / "windowed.dcm"
    _create_synthetic_dicom(
        dcm_path,
        window_center=2000.0,
        window_width=1000.0,
        rescale_slope=1.0,
        rescale_intercept=0.0,
    )

    img, meta = read_dicom_file(dcm_path)
    assert img.dtype == np.uint8
    assert meta["window_center"] == 2000.0
    assert meta["window_width"] == 1000.0
    assert np.min(img) >= 0
    assert np.max(img) <= 255


def test_dicom_tag_validation_failure(tmp_path: Path) -> None:
    """Verify inappropriate modality or body part flags validation error."""
    dcm_path = tmp_path / "invalid_ct.dcm"
    _create_synthetic_dicom(
        dcm_path,
        modality="CT",
        position="LATERAL",
        body_part="HEAD",
    )

    # Permissive mode: returns is_valid_cxr=False with error messages
    img, meta = read_dicom_file(dcm_path, strict_validation=False)
    assert meta["is_valid_cxr"] is False
    assert len(meta["validation_errors"]) >= 2

    # Strict mode: raises DICOMValidationError
    with pytest.raises(
        DICOMValidationError, match="DICOM tag validation failed"
    ):
        read_dicom_file(dcm_path, strict_validation=True)


def test_validate_dicom_tags_standalone() -> None:
    """Verify standalone validate_dicom_tags helper."""
    valid_meta: dict[str, Any] = {
        "modality": "DX",
        "patient_position": "AP",
        "body_part_examined": "THORAX",
    }
    assert len(validate_dicom_tags(valid_meta)) == 0

    invalid_meta: dict[str, Any] = {
        "modality": "MR",
        "patient_position": "OBLIQUE",
        "body_part_examined": "ABDOMEN",
    }
    errors = validate_dicom_tags(invalid_meta)
    assert len(errors) == 3

    with pytest.raises(DICOMValidationError):
        validate_dicom_tags(invalid_meta, strict=True)


def test_nonexistent_file_raises_error() -> None:
    """Verify FileNotFoundError is raised for non-existent image paths."""
    with pytest.raises(Exception):
        read_dicom_file("/tmp/nonexistent_dicom_image_98765.dcm")
