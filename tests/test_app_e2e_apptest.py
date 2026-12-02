"""Streamlit AppTest end-to-end verification across 6 cases & all tabs."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
import pytest
from streamlit.testing.v1 import AppTest

import streamlit_app as app
from tb_detection.core.eval.sentences import fmt_pct

ROOT = Path(__file__).resolve().parents[1]


def _make_dicom_bytes(patient_id: str = "SECRET_PHI_999") -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds = FileDataset("case.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.PatientID = patient_id
    ds.PatientName = "Restricted Name"
    ds.StudyInstanceUID = "1.2.840.99999"
    ds.Modality = "DX"
    ds.PatientPosition = "PA"
    ds.BodyPartExamined = "CHEST"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = 128
    ds.Columns = 128
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    arr = np.full((128, 128), 160, dtype=np.uint8)
    arr[20:108, 22:54] = 55
    arr[20:108, 74:106] = 55
    ds.PixelData = arr.tobytes()
    buf = BytesIO()
    ds.save_as(buf)
    return buf.getvalue()


@pytest.mark.slow
def test_apptest_six_fixed_cases_all_tabs_and_text_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all 6 fixed cases and 6 tabs in Streamlit AppTest."""
    if not (ROOT / "results").is_dir():
        pytest.skip("results/ not available")

    qc_fail_path = tmp_path / "qc_flat_dark.png"
    Image.fromarray(np.full((128, 128), 8, dtype=np.uint8)).save(qc_fail_path)
    dcm_path = tmp_path / "synthetic_case.dcm"
    dcm_path.write_bytes(_make_dicom_bytes("SECRET_PHI_999"))

    monkeypatch.setenv(
        "TB_TEST_EXTRA_SAMPLES",
        json.dumps(
            {
                "Unit QC-Fail Dark Image": str(qc_fail_path),
                "Unit Synthetic DICOM": str(dcm_path),
            }
        ),
    )

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6

    # Case 1 & 4: Borderline sample + False positive markings (CHNCXR_0005_0)
    at.sidebar.selectbox[0].set_value(
        "Shenzhen Normal Legacy CLAHE (CHNCXR_0005_0)"
    ).run()
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Indeterminate" in md_text
    assert "Confidence" not in md_text
    assert "Elevated Tuberculosis Probability" not in md_text
    assert "Research prototype. Not reviewed by a radiologist." in md_text

    df_models = at.dataframe[0].value
    assert "TB score" in df_models.columns
    assert "False positive" in "\n".join(df_models["Output vs known label"])
    # Text consistency: every displayed score matches CaseResult formatting
    for sc in df_models["TB score"]:
        assert sc.endswith("%")

    # Disable occlusion (checkbox[1]) for quick verification of extra cases
    at.sidebar.checkbox[1].set_value(False).run()

    # Case 2: Clear Normal (v2 clean CHNCXR_0005_0)
    at.sidebar.selectbox[0].set_value(
        "Shenzhen Normal Case (CHNCXR_0005_0, v2 clean)"
    ).run()
    assert not at.exception
    assert "Below threshold" in "\n".join(m.value for m in at.markdown)

    # Case 3: Clear TB (v2 clean CHNCXR_0340_1)
    at.sidebar.selectbox[0].set_value(
        "Shenzhen TB Case (CHNCXR_0340_1, v2 clean)"
    ).run()
    assert not at.exception
    assert "Above threshold" in "\n".join(m.value for m in at.markdown)

    # Case 5 & 6: QC-Fail + Synthetic DICOM rendered through full AppTest UI
    def _run_extra_samples() -> None:
        import json
        import os

        import streamlit_app as _app

        extra = json.loads(os.environ["TB_TEST_EXTRA_SAMPLES"])
        _app.SAMPLE_CASES.update(extra)
        _app.main()

    at2 = AppTest.from_function(_run_extra_samples, default_timeout=180)
    at2.run()
    assert not at2.exception
    at2.sidebar.checkbox[1].set_value(False).run()
    at2.sidebar.selectbox[0].set_value("Unit QC-Fail Dark Image").run()
    assert not at2.exception
    assert "FAIL" in "\n".join(m.value for m in at2.markdown)

    # Case 6: Synthetic DICOM with PHI tags stripped (show_tech=True)
    at2.sidebar.checkbox[2].set_value(True).run()
    at2.sidebar.selectbox[0].set_value("Unit Synthetic DICOM").run()
    assert not at2.exception
    full_page_txt = "\n".join(
        [m.value for m in at2.markdown] + [str(j.value) for j in at2.json]
    )
    assert "SECRET_PHI_999" not in full_page_txt
    assert "Restricted Name" not in full_page_txt
    assert "DICOM" in full_page_txt

    # Verify fmt_pct matches CaseResult consistency on decoded DICOM
    g, p, dm, err = app.decode_uploaded_radiograph(
        dcm_path.read_bytes(), "synthetic_case.dcm"
    )
    assert err is None and g is not None and dm is not None
    case_dcm, pdf_dcm = app._run_cached_case_pipeline(
        p["sha256_full"],
        g.tobytes(),
        g.shape,
        p,
        dm,
        "Unknown",
        0.45,
        True,
        False,
        True,
    )
    assert pdf_dcm.startswith(b"%PDF")
    assert (
        fmt_pct(case_dcm.verdict.ensemble_tb_prob)
        in case_dcm.verdict.headline_sentence
    )
