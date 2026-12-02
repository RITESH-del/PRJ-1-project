"""Tests for CaseResult assembly, decoding, and synchronized PDF report."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

import streamlit_app as app
from tb_detection.core.data.quality_check import check_image_quality
from tb_detection.core.eval.case_result import (
    LungZoneBreakdown,
    ModelCaseResult,
    OcclusionResult,
    ProvenanceInfo,
)
from tb_detection.core.eval.multi_approach_inference import (
    assemble_case_result,
    default_approach_specs,
)
from tb_detection.core.eval.pdf_report import generate_patient_pdf_report
from tb_detection.core.eval.sentences import build_model_reasoning


def _mock_model_case(
    idx: int, prob: float, tau: float = 0.50
) -> ModelCaseResult:
    spec = default_approach_specs(Path("results"))[idx]
    gray = np.full((224, 224), 120, dtype=np.uint8)
    heat = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    above = prob >= tau
    zones = LungZoneBreakdown(
        peak_coords=(80, 112),
        peak_grid_size=(224, 224),
        peak_region="RM",
        peak_region_name="Right middle lung (RM)",
        highest_mean_lung_zone="RM",
        highest_mean_lung_zone_name="Right middle lung (RM)",
        peak_vs_mean_agree=True,
        mean_region_energies={
            "RU": 0.18,
            "RM": 0.72,
            "RL": 0.25,
            "LU": 0.14,
            "LM": 0.11,
            "LL": 0.09,
            "Outside": 0.04,
        },
        inside_lung_fraction=0.78,
        outside_lung_fraction=0.22,
        border_marker_fraction=0.02,
        outside_lung_warning=False,
        lung_area_fraction=0.31,
        segmentation_confidence=0.90,
    )
    deltas = {
        "RU": -1.5,
        "RM": -8.2,
        "RL": -2.1,
        "LU": 0.4,
        "LM": 0.1,
        "LL": -0.5,
    }
    post = {z: max(0.0, min(1.0, prob + d / 100.0)) for z, d in deltas.items()}
    actual_deltas = {z: round((post[z] - prob) * 100.0, 2) for z in deltas}
    strongest = min(actual_deltas, key=lambda k: actual_deltas[k])
    occ = OcclusionResult(
        deltas_pp=actual_deltas,
        black_patch_deltas_pp=actual_deltas,
        max_black_diff_pp=0.8,
        sensitivity_note=(
            "Black-patch and neutral-blur fills agree within 0.8 pp."
        ),
        strongest_support_zone=strongest,
        strongest_delta_pp=actual_deltas[strongest],
        decision_flipped=False,
        flipped_zones=(),
        gradcam_occlusion_spearman=0.82,
        gradcam_occlusion_top_match=(strongest == "RM"),
        agreement_status="Agree" if strongest == "RM" else "Disagree",
        post_occlusion_probs=post,
    )
    m = ModelCaseResult(
        key=spec.key,
        approach_code=spec.approach_code,
        approach_label=spec.approach_label,
        short_title=spec.short_title,
        run_id=spec.run_id,
        backbone=spec.backbone,
        input_size=(224, 224),
        transform_mode="imagenet_rgb",
        eval_augmentation_mode="none",
        raw_tb_prob=prob,
        temperature=1.25,
        calibrated_tb_prob=prob,
        calibrated_normal_prob=1.0 - prob,
        cutoff_youden=tau,
        cutoff_sens95=0.10,
        active_cutoff=tau,
        cutoff_criterion="Youden J (validation only)",
        cutoff_val_split="val pooled_s44",
        val_n=1114,
        val_specificity_at_cutoff=0.9857,
        val_sensitivity_at_cutoff=0.9802,
        high_sensitivity_low_spec_flag=(tau < 0.15),
        above_cutoff=above,
        above_50pct=(prob >= 0.50),
        margin_pp=(prob - tau) * 100.0,
        split_in_model="test",
        training_overlap_warning="",
        outcome_vs_known_label="False positive" if above else "Correct",
        atypical_calibration_note="",
        warning_badges=(),
        unseen_accuracy_str="72.7%",
        pooled_accuracy_str="98.3%",
        zones=zones,
        occlusion=occ,
        cam_heatmap=heat,
        lung_mask=np.ones((224, 224), dtype=np.uint8) * 255,
        zone_map=np.ones((224, 224), dtype=np.uint8),
        input_preview_gray=gray,
        reasoning_sentence="",
        ensemble_weight=spec.ensemble_weight,
    )
    return replace(m, reasoning_sentence=build_model_reasoning(m))


def test_default_approach_specs_cover_all_approaches() -> None:
    specs = default_approach_specs(Path("results"))
    codes = {s.approach_code for s in specs}
    assert codes == {"a1_pooled", "a2_loso", "a3_foundation", "a4_privileged"}
    assert len({s.key for s in specs}) == len(specs)


def test_assemble_and_generate_complete_pdf_report() -> None:
    gray = np.full((256, 256), 110, dtype=np.uint8)
    gray[40:210, 40:100] = 65
    gray[40:210, 155:215] = 65
    iqa = check_image_quality(gray)
    ch = np.full((518, 518), 110, dtype=np.uint8)

    outs = [
        _mock_model_case(0, 0.92),
        _mock_model_case(1, 0.08, tau=0.081),
        _mock_model_case(2, 0.83),
        _mock_model_case(3, 0.03),
        _mock_model_case(4, 0.59),
    ]
    prov = ProvenanceInfo(
        filename="unit_case_0.png",
        file_format="PNG (L)",
        width=256,
        height=256,
        size_kb=25.0,
        sha256="deadbeef1234",
        phash="903d0b195d4e3cd7",
        dhash="719617b6b2b0f0f0",
        mean_intensity=105.0,
        std_intensity=18.0,
        matched_manifest=True,
        match_type="exact_sha256",
        hamming_distance=0,
        matched_source="shenzhen",
        matched_hospital="shenzhen",
        matched_label="Normal",
        filename_inferred_label="Normal",
        filename_inference_note="Label inferred from filename pattern.",
        user_known_label="Normal",
        effective_known_label="Normal",
        known_label_source="user_override",
        is_legacy_clahe_processed=False,
        legacy_clahe_warning="",
        lr_orientation="PA projection assumption (image-left = patient right)",
        dicom_technical_metadata=None,
    )
    case = assemble_case_result(
        provenance=prov,
        iqa_result=iqa,
        original_gray=gray,
        radiomic_channels=(ch, ch, ch),
        models=outs,
        ensemble_cutoff=0.45,
        benchmark_meta={},
    )
    assert case.verdict.state == "Indeterminate"
    assert case.verdict.models_above_cutoff == 3
    assert case.verdict.models_above_50pct == 3

    pdf_bytes = generate_patient_pdf_report(case, case_label="unit_case_0.png")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 50_000

    reader = PdfReader(BytesIO(pdf_bytes))
    assert len(reader.pages) >= 4
    full_txt = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Indeterminate" in full_txt
    assert "deadbeef1234" in full_txt
    assert "Confidence" not in full_txt
    assert "Research prototype. Not reviewed by a radiologist." in full_txt


def test_decode_uploaded_radiograph_valid_and_invalid() -> None:
    buf = BytesIO()
    Image.fromarray(np.full((64, 64), 90, dtype=np.uint8)).save(
        buf, format="PNG"
    )
    gray, props, dcm, err = app.decode_uploaded_radiograph(
        buf.getvalue(), "synth.png"
    )
    assert err is None
    assert gray is not None
    assert gray.shape == (64, 64)
    assert props["width"] == 64
    assert props["height"] == 64
    assert dcm is None

    bad_gray, _, _, bad_err = app.decode_uploaded_radiograph(
        b"not-an-image", "broken.png"
    )
    assert bad_gray is None
    assert bad_err is not None
