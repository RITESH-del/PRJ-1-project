"""Unit tests for v2 verdicts, formatting, lung zones, occlusion, and prose."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
import pytest

from tb_detection.core.data.dicom_handler import (
    read_dicom_file,
    strip_dicom_phi_metadata,
)
from tb_detection.core.data.quality_check import check_image_quality
from tb_detection.core.eval.case_result import (
    LungZoneBreakdown,
    ModelCaseResult,
    OcclusionResult,
    ProvenanceInfo,
)
from tb_detection.core.eval.lung_zones import (
    analyze_cam_in_lung_zones,
    build_lung_zone_masks,
)
from tb_detection.core.eval.multi_approach_inference import (
    assemble_case_result,
    infer_filename_label_hint,
)
from tb_detection.core.eval.sentences import (
    assert_case_consistency,
    classify_outcome,
    compute_verdict_state,
    fmt_auc,
    fmt_pct,
    fmt_pp,
)


def _synthetic_chest_with_mask(
    size: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((size, size), 180, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[20:100, 18:52] = 255
    mask[20:100, 68:102] = 255
    img[mask > 0] = 60
    return img, mask


def _synthetic_model(
    key: str,
    prob: float,
    cutoff: float,
    *,
    peak_zone: str = "RL",
    mean_zone: str = "RL",
    occ_deltas: dict[str, float] | None = None,
) -> ModelCaseResult:
    gray = np.full((64, 64), 100, dtype=np.uint8)
    energies = {
        "RU": 0.1,
        "RM": 0.2,
        "RL": 0.3,
        "LU": 0.15,
        "LM": 0.12,
        "LL": 0.11,
        "Outside": 0.05,
    }
    energies[mean_zone] = 0.85
    zones = LungZoneBreakdown(
        peak_coords=(18, 45),
        peak_grid_size=(64, 64),
        peak_region=peak_zone,
        peak_region_name=peak_zone,
        highest_mean_lung_zone=mean_zone,
        highest_mean_lung_zone_name=mean_zone,
        peak_vs_mean_agree=(peak_zone == mean_zone),
        mean_region_energies=energies,
        inside_lung_fraction=0.72,
        outside_lung_fraction=0.28,
        border_marker_fraction=0.04,
        outside_lung_warning=(peak_zone == "Outside"),
        lung_area_fraction=0.30,
        segmentation_confidence=0.9,
    )
    deltas = occ_deltas or {
        "RU": -1.2,
        "RM": -2.5,
        "RL": -6.0,
        "LU": 0.5,
        "LM": 0.2,
        "LL": -0.3,
    }
    post_probs = {
        z: max(0.0, min(1.0, prob + d / 100.0)) for z, d in deltas.items()
    }
    strongest = min(deltas, key=lambda k: deltas[k])
    occ = OcclusionResult(
        deltas_pp=deltas,
        black_patch_deltas_pp=deltas,
        max_black_diff_pp=0.4,
        sensitivity_note="Agree within 0.4 pp",
        strongest_support_zone=strongest,
        strongest_delta_pp=deltas[strongest],
        decision_flipped=False,
        flipped_zones=(),
        gradcam_occlusion_spearman=0.8,
        gradcam_occlusion_top_match=(strongest == mean_zone),
        agreement_status="Agree" if strongest == mean_zone else "Disagree",
        post_occlusion_probs=post_probs,
    )
    above = prob >= cutoff
    margin = (prob - cutoff) * 100.0
    from dataclasses import replace
    from tb_detection.core.eval.sentences import build_model_reasoning

    m = ModelCaseResult(
        key=key,
        approach_code="a1_pooled",
        approach_label="Approach 1",
        short_title=f"Model {key}",
        run_id=key,
        backbone="mock",
        input_size=(64, 64),
        transform_mode="imagenet_rgb",
        eval_augmentation_mode="none",
        raw_tb_prob=prob,
        temperature=1.2,
        calibrated_tb_prob=prob,
        calibrated_normal_prob=1.0 - prob,
        cutoff_youden=cutoff,
        cutoff_sens95=0.1,
        active_cutoff=cutoff,
        cutoff_criterion="Youden J",
        cutoff_val_split="val",
        val_n=100,
        val_specificity_at_cutoff=0.95,
        val_sensitivity_at_cutoff=0.95,
        high_sensitivity_low_spec_flag=(cutoff < 0.15),
        above_cutoff=above,
        above_50pct=(prob >= 0.5),
        margin_pp=margin,
        split_in_model="test",
        training_overlap_warning="",
        outcome_vs_known_label=classify_outcome(above, "Normal"),
        atypical_calibration_note="",
        warning_badges=(),
        unseen_accuracy_str="not available",
        pooled_accuracy_str="95.0%",
        zones=zones,
        occlusion=occ,
        cam_heatmap=np.zeros((64, 64), dtype=np.float32),
        lung_mask=np.ones((64, 64), dtype=np.uint8),
        zone_map=np.zeros((64, 64), dtype=np.uint8),
        input_preview_gray=gray,
        reasoning_sentence="",
        ensemble_weight=0.20,
    )
    return replace(m, reasoning_sentence=build_model_reasoning(m))


def test_formatting_and_outcomes() -> None:
    assert fmt_pct(0.4974) == "49.7%"
    assert fmt_auc(0.99846) == "0.998"
    assert fmt_pp(11.54) == "+11.5 pp"
    assert fmt_pp(-3.82) == "-3.8 pp"
    assert classify_outcome(True, "Normal") == "False positive"
    assert classify_outcome(False, "TB") == "False negative"
    assert classify_outcome(True, "TB") == "Correct"
    assert classify_outcome(True, None) == "Unknown"


def test_three_state_verdict_and_disagreement() -> None:
    st_ind, dis_ind, _, _ = compute_verdict_state(
        0.497,
        0.45,
        [0.937, 0.083, 0.833, 0.027, 0.594],
        [True, True, True, False, True],
    )
    assert st_ind == "Indeterminate"
    assert dis_ind is True

    st_abv, dis_abv, _, _ = compute_verdict_state(
        0.88, 0.45, [0.90, 0.85, 0.89, 0.87, 0.86], [True] * 5
    )
    assert st_abv == "Above threshold"
    assert dis_abv is False

    st_bel, dis_bel, _, _ = compute_verdict_state(
        0.10, 0.45, [0.12, 0.08, 0.11, 0.07, 0.12], [False] * 5
    )
    assert st_bel == "Below threshold"
    assert dis_bel is False


def test_lung_zone_assignment_midline_border_outside_and_orientation() -> None:
    img, mask = _synthetic_chest_with_mask(120)
    zm_pa, _lm, bm, _, _ = build_lung_zone_masks(
        img, pa_orientation=True, precomputed_lung_mask=mask
    )
    # Border 4% (rows 0..4, 115..119) must always be Outside
    assert np.all(zm_pa["Outside"][:5, :])
    assert np.all(bm[:5, :] > 0)
    # Neck/midline gap between lungs (x=60, y=30) must be Outside
    assert bool(zm_pa["Outside"][30, 60])
    # PA: image-left (x=35) top third (y=25) -> Patient RU
    assert bool(zm_pa["RU"][25, 35])
    # PA: image-right (x=85) bottom third (y=92) -> Patient LL
    assert bool(zm_pa["LL"][92, 85])

    zm_rev, _, _, _, _ = build_lung_zone_masks(
        img, pa_orientation=False, precomputed_lung_mask=mask
    )
    assert bool(zm_rev["LU"][25, 35])
    assert bool(zm_rev["RL"][92, 85])


def test_peak_vs_mean_zone_and_sentence_consistency_raises() -> None:
    img, mask = _synthetic_chest_with_mask(120)
    cam = np.zeros((120, 120), dtype=np.float32)
    # Single hot spike in Outside (neck at x=60, y=25) while high mean is LL
    cam[25, 60] = 1.0
    cam[75:98, 70:100] = 0.7
    bd, _, _ = analyze_cam_in_lung_zones(
        cam, img, pa_orientation=True, precomputed_lung_mask=mask
    )
    assert bd.peak_region == "Outside"
    assert bd.highest_mean_lung_zone == "LL"
    assert bd.peak_vs_mean_agree is False
    assert bd.outside_lung_warning is True

    prov = ProvenanceInfo(
        filename="CHNCXR_0005_0.png",
        file_format="PNG",
        width=64,
        height=64,
        size_kb=10.0,
        sha256="abc123",
        phash="0000",
        dhash="0000",
        mean_intensity=100.0,
        std_intensity=20.0,
        matched_manifest=False,
        match_type="none",
        hamming_distance=None,
        matched_source=None,
        matched_hospital=None,
        matched_label=None,
        filename_inferred_label="Normal",
        filename_inference_note="Label inferred from filename pattern.",
        user_known_label="Normal",
        effective_known_label="Normal",
        known_label_source="user_override",
        is_legacy_clahe_processed=False,
        legacy_clahe_warning="",
        lr_orientation="PA projection assumption",
        dicom_technical_metadata=None,
    )
    models = [_synthetic_model(f"m{i}", 0.1 + 0.18 * i, 0.4) for i in range(5)]
    gray = np.full((64, 64), 100, dtype=np.uint8)
    case = assemble_case_result(
        provenance=prov,
        iqa_result=check_image_quality(gray),
        original_gray=gray,
        radiomic_channels=(gray, gray, gray),
        models=models,
        ensemble_cutoff=0.45,
        benchmark_meta={},
    )
    assert_case_consistency(case)

    from dataclasses import replace

    bad_verdict = replace(case.verdict, models_above_cutoff=99)
    bad_case = replace(case, verdict=bad_verdict)
    with pytest.raises(ValueError, match="Vote count mismatch"):
        assert_case_consistency(bad_case)

    bad_sent = dict(case.summary_sentences)
    bad_sent["headline"] = "TB (49.7% Confidence)"
    with pytest.raises(ValueError, match="Forbidden 'confidence'"):
        assert_case_consistency(replace(case, summary_sentences=bad_sent))


def test_dicom_phi_stripping() -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds = FileDataset("test.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.PatientID = "PRIVATE_PATIENT_42"
    ds.PatientName = "Jane Doe"
    ds.StudyInstanceUID = "1.2.3.4.5.999"
    ds.Modality = "DX"
    ds.PatientPosition = "PA"
    ds.BodyPartExamined = "CHEST"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = 64
    ds.Columns = 64
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = np.full((64, 64), 110, dtype=np.uint8).tobytes()

    buf = BytesIO()
    ds.save_as(buf)
    buf.seek(0)
    arr, raw_meta = read_dicom_file(buf)
    assert arr.shape == (64, 64)
    clean = strip_dicom_phi_metadata(raw_meta)
    assert clean is not None
    assert "patient_id" not in clean
    assert "study_instance_uid" not in clean
    assert clean["modality"] == "DX"

    lbl, note = infer_filename_label_hint("CHNCXR_0005_0.png")
    assert lbl == "Normal"
    assert "filename pattern" in note
