"""Typed CaseResult data contract driving both Streamlit UI and PDF report.

Every rendered probability, threshold, vote count, lung zone attribution,
occlusion delta, provenance record, and benchmark reference originates here.
No numbers or clinical calls may be recomputed in the presentation layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

LUNG_ZONE_CODES: tuple[str, ...] = ("RU", "RM", "RL", "LU", "LM", "LL")
ALL_ATTRIBUTION_REGIONS: tuple[str, ...] = LUNG_ZONE_CODES + ("Outside",)
ZONE_FULL_NAMES: dict[str, str] = {
    "RU": "Right upper lung (RU)",
    "RM": "Right middle lung (RM)",
    "RL": "Right lower lung (RL)",
    "LU": "Left upper lung (LU)",
    "LM": "Left middle lung (LM)",
    "LL": "Left lower lung (LL)",
    "Outside": "Outside lung fields",
}


@dataclass(frozen=True)
class ProvenanceInfo:
    """File diagnostics, non-PII manifest match, and ground-truth state."""

    filename: str
    file_format: str
    width: int
    height: int
    size_kb: float
    sha256: str
    phash: str
    dhash: str
    mean_intensity: float
    std_intensity: float
    matched_manifest: bool
    match_type: str
    hamming_distance: int | None
    matched_source: str | None
    matched_hospital: str | None
    matched_label: str | None
    filename_inferred_label: str | None
    filename_inference_note: str
    user_known_label: str
    effective_known_label: str | None
    known_label_source: str
    is_legacy_clahe_processed: bool
    legacy_clahe_warning: str
    lr_orientation: str
    dicom_technical_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class LungZoneBreakdown:
    """Lung-mask-segmented Grad-CAM zone attribution on a single radiograph."""

    peak_coords: tuple[int, int]
    peak_grid_size: tuple[int, int]
    peak_region: str
    peak_region_name: str
    highest_mean_lung_zone: str
    highest_mean_lung_zone_name: str
    peak_vs_mean_agree: bool
    mean_region_energies: dict[str, float]
    inside_lung_fraction: float
    outside_lung_fraction: float
    border_marker_fraction: float
    outside_lung_warning: bool
    lung_area_fraction: float
    segmentation_confidence: float


@dataclass(frozen=True)
class OcclusionResult:
    """Neutral-fill lung-zone occlusion perturbation and agreement check."""

    deltas_pp: dict[str, float]
    black_patch_deltas_pp: dict[str, float]
    max_black_diff_pp: float
    sensitivity_note: str
    strongest_support_zone: str
    strongest_delta_pp: float
    decision_flipped: bool
    flipped_zones: tuple[str, ...]
    gradcam_occlusion_spearman: float | None
    gradcam_occlusion_top_match: bool
    agreement_status: str
    post_occlusion_probs: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelCaseResult:
    """Verified inference, calibration, and XAI output for one model."""

    key: str
    approach_code: str
    approach_label: str
    short_title: str
    run_id: str
    backbone: str
    input_size: tuple[int, int]
    transform_mode: str
    eval_augmentation_mode: str
    raw_tb_prob: float
    temperature: float
    calibrated_tb_prob: float
    calibrated_normal_prob: float
    cutoff_youden: float
    cutoff_sens95: float
    active_cutoff: float
    cutoff_criterion: str
    cutoff_val_split: str
    val_n: int | None
    val_specificity_at_cutoff: float | None
    val_sensitivity_at_cutoff: float | None
    high_sensitivity_low_spec_flag: bool
    above_cutoff: bool
    above_50pct: bool
    margin_pp: float
    split_in_model: str
    training_overlap_warning: str
    outcome_vs_known_label: str
    atypical_calibration_note: str
    warning_badges: tuple[str, ...]
    unseen_accuracy_str: str
    pooled_accuracy_str: str
    zones: LungZoneBreakdown
    occlusion: OcclusionResult | None
    cam_heatmap: np.ndarray | None
    lung_mask: np.ndarray | None
    zone_map: np.ndarray | None
    input_preview_gray: np.ndarray
    reasoning_sentence: str
    ensemble_weight: float


@dataclass(frozen=True)
class VerdictInfo:
    """Three-state verdict, disagreement stats, and alternative thresholds."""

    state: str
    ensemble_tb_prob: float
    ensemble_normal_prob: float
    ensemble_cutoff: float
    margin_pp: float
    models_above_cutoff: int
    models_above_50pct: int
    total_models: int
    min_prob: float
    max_prob: float
    spread_range_pp: float
    prob_std_pp: float
    disagreement_triggered: bool
    borderline_triggered: bool
    indeterminate_rule_description: str
    outcome_vs_known_label: str
    headline_sentence: str
    outcome_sentence: str
    alternative_threshold_verdicts: list[dict[str, Any]]
    what_if_ensembles: list[dict[str, Any]]


@dataclass(frozen=True)
class CaseResult:
    """Single canonical typed object shared across UI, sentences, and PDF."""

    provenance: ProvenanceInfo
    iqa_passed: bool
    iqa_code: str
    iqa_message: str
    iqa_details: dict[str, Any]
    original_gray: np.ndarray
    radiomic_channels: tuple[np.ndarray, np.ndarray, np.ndarray]
    models: tuple[ModelCaseResult, ...]
    ensemble_weights: dict[str, float]
    verdict: VerdictInfo
    summary_sentences: dict[str, str]
    metadata_version: str
    results_git_commit: str
    split_hashes: dict[str, str]
