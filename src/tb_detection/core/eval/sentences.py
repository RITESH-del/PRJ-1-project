"""Single verified sentence generator, verdict logic, and consistency checks.

All human-readable prose for both the Streamlit UI and ReportLab PDF report
must be generated here directly from CaseResult fields, eliminating UI
recomputation and verifying arithmetic, vote, zone, and sign consistency.
"""

from __future__ import annotations

import re

from tb_detection.core.eval.case_result import (
    CaseResult,
    ModelCaseResult,
    ProvenanceInfo,
    VerdictInfo,
)

DISAGREEMENT_RANGE_LIMIT_PP = 30.0
DISAGREEMENT_STD_LIMIT_PP = 15.0
BORDERLINE_MARGIN_PP = 5.0


def fmt_pct(prob: float) -> str:
    """Format probability in [0, 1] consistently with 1 decimal percent."""
    return f"{float(prob) * 100.0:.1f}%"


def fmt_auc(auc: float) -> str:
    """Format ROC-AUC consistently with 3 decimals."""
    return f"{float(auc):.3f}"


def fmt_pp(delta_pp: float, *, signed: bool = True) -> str:
    """Format probability difference in percentage points (pp)."""
    val = float(delta_pp)
    if abs(val) < 0.05:
        val = 0.0
    if signed:
        return f"{val:+.1f} pp"
    return f"{val:.1f} pp"


def classify_outcome(above_cutoff: bool, known_label: str | None) -> str:
    """Compare binary threshold call against known label plainly."""
    if known_label not in ("Normal", "TB"):
        return "Unknown"
    if above_cutoff and known_label == "TB":
        return "Correct"
    if not above_cutoff and known_label == "Normal":
        return "Correct"
    if above_cutoff and known_label == "Normal":
        return "False positive"
    return "False negative"


def compute_verdict_state(
    ensemble_tb_prob: float,
    ensemble_cutoff: float,
    model_probs: list[float],
    model_above_flags: list[bool],
) -> tuple[str, bool, bool, str]:
    """Evaluate three-state verdict (Above threshold / Indeterminate / Below).

    An asymmetric validation-derived probability band is NOT fabricated across
    the 5 heterogeneous UI checkpoints because 0 validation scans overlap
    across their four distinct split assignments. Instead, Indeterminate is
    triggered strictly when inter-model disagreement exceeds documented limits
    (probability range >= 30.0 pp or std >= 15.0 pp across models).
    """
    n_models = len(model_probs)
    min_p = min(model_probs) if model_probs else 0.0
    max_p = max(model_probs) if model_probs else 0.0
    range_pp = (max_p - min_p) * 100.0
    if n_models > 0:
        mean_p = sum(model_probs) / n_models
        std_pp = (
            (sum((p - mean_p) ** 2 for p in model_probs) / n_models) ** 0.5
        ) * 100.0
    else:
        std_pp = 0.0
    margin_pp = (ensemble_tb_prob - ensemble_cutoff) * 100.0
    unanimous = n_models > 0 and (
        all(model_above_flags) or not any(model_above_flags)
    )
    disagreement = (not unanimous) and (
        range_pp >= DISAGREEMENT_RANGE_LIMIT_PP
        or std_pp >= DISAGREEMENT_STD_LIMIT_PP
    )
    borderline = abs(margin_pp) <= BORDERLINE_MARGIN_PP
    rule_desc = (
        "Indeterminate when models disagree on cutoff calls and score range "
        ">= 30.0 pp or std >= 15.0 pp. A joint validation probability band "
        "around cutoff 45.0% is not available because the 5 checkpoints share "
        "0 validation scans (see benchmark metadata)."
    )
    if disagreement:
        return "Indeterminate", True, borderline, rule_desc
    if ensemble_tb_prob >= ensemble_cutoff:
        return "Above threshold", False, borderline, rule_desc
    return "Below threshold", False, borderline, rule_desc


def build_model_reasoning(model: ModelCaseResult) -> str:
    """Build verified, contradiction-free reasoning sentence for one model."""
    pos_word = "above" if model.above_cutoff else "below"
    signed_margin = fmt_pp(model.margin_pp, signed=True)
    call_txt = (
        f"above validation cutoff ({pos_word} by {signed_margin})"
        if model.above_cutoff
        else f"below validation cutoff ({pos_word} by {signed_margin})"
    )
    zones = model.zones
    if zones.peak_vs_mean_agree:
        loc_txt = (
            f"Peak location at ({zones.peak_coords[0]}, "
            f"{zones.peak_coords[1]}) on {zones.peak_grid_size[0]}x"
            f"{zones.peak_grid_size[1]} grid and highest-mean lung zone agree "
            f"in {zones.peak_region_name}."
        )
    else:
        loc_txt = (
            f"Peak location falls in {zones.peak_region_name} at "
            f"({zones.peak_coords[0]}, {zones.peak_coords[1]}) on "
            f"{zones.peak_grid_size[0]}x{zones.peak_grid_size[1]} grid, "
            f"while highest-mean lung attribution is in "
            f"{zones.highest_mean_lung_zone_name} (peak and mean zone "
            f"disagree)."
        )
    pct_in = f"{zones.inside_lung_fraction * 100.0:.1f}%"
    pct_out = f"{zones.outside_lung_fraction * 100.0:.1f}%"
    outside_warn = (
        " Attention mostly outside the lungs."
        if zones.outside_lung_warning
        else ""
    )
    occ_txt = ""
    if model.occlusion is not None:
        occ = model.occlusion
        flip_txt = (
            " Decision changed under occlusion ("
            f"{', '.join(occ.flipped_zones)})."
            if occ.decision_flipped
            else " Cutoff call did not change under any single-zone mask."
        )
        occ_txt = (
            f" Neutral occlusion of {occ.strongest_support_zone} shifted "
            f"TB score by {fmt_pp(occ.strongest_delta_pp)} (Grad-CAM and "
            f"occlusion {occ.agreement_status.lower()}).{flip_txt}"
        )
    return (
        f"TB score {fmt_pct(model.calibrated_tb_prob)} (raw "
        f"{fmt_pct(model.raw_tb_prob)}, T*={model.temperature:.2f}) sits "
        f"{call_txt} against tau={fmt_pct(model.active_cutoff)}. "
        f"{loc_txt} Inside-lung attribution is {pct_in} ({pct_out} outside)."
        f"{outside_warn}{occ_txt}"
    )


def build_headline_sentences(
    verdict: VerdictInfo,
    models: tuple[ModelCaseResult, ...],
    provenance: ProvenanceInfo,
) -> dict[str, str]:
    """Generate checked summary prose from VerdictInfo and ProvenanceInfo."""
    lo_s = fmt_pct(verdict.min_prob)
    hi_s = fmt_pct(verdict.max_prob)
    ens_s = fmt_pct(verdict.ensemble_tb_prob)
    cut_s = fmt_pct(verdict.ensemble_cutoff)
    if verdict.state == "Indeterminate":
        headline = (
            f"Models disagree ({lo_s} to {hi_s}, range "
            f"{fmt_pp(verdict.spread_range_pp, signed=False)}, std "
            f"{fmt_pp(verdict.prob_std_pp, signed=False)}); ensemble TB score "
            f"{ens_s} vs cutoff {cut_s} is marked Indeterminate."
        )
    elif verdict.state == "Above threshold":
        headline = (
            f"Ensemble TB score {ens_s} is above cutoff {cut_s} by "
            f"{fmt_pp(verdict.margin_pp)} ({verdict.models_above_cutoff} of "
            f"{verdict.total_models} models above own validation cutoff; "
            f"{verdict.models_above_50pct} of {verdict.total_models} above "
            f"50.0%)."
        )
    else:
        headline = (
            f"Ensemble TB score {ens_s} is below cutoff {cut_s} by "
            f"{fmt_pp(verdict.margin_pp)} ({verdict.models_above_cutoff} of "
            f"{verdict.total_models} models above own validation cutoff; "
            f"{verdict.models_above_50pct} of {verdict.total_models} above "
            f"50.0%)."
        )

    eff_lbl = provenance.effective_known_label
    if eff_lbl in ("Normal", "TB"):
        n_fp = sum(
            1 for m in models if m.outcome_vs_known_label == "False positive"
        )
        n_fn = sum(
            1 for m in models if m.outcome_vs_known_label == "False negative"
        )
        n_ok = sum(1 for m in models if m.outcome_vs_known_label == "Correct")
        outcome_line = (
            f"Known label is {eff_lbl} ({provenance.known_label_source}): "
            f"ensemble verdict is {verdict.outcome_vs_known_label}; across "
            f"individual models, {n_ok} correct, {n_fp} false positive, "
            f"{n_fn} false negative."
        )
    else:
        outcome_line = (
            "Known ground-truth label is Unknown; outcome accuracy vs label "
            "cannot be scored."
        )

    return {
        "headline": headline,
        "outcome": outcome_line,
        "occlusion_note": (
            "Delta = P(masked) - P(original) in pp: negative bars mean hiding "
            "that lung zone lowered the model's TB score. Occlusion creates "
            "out-of-distribution inputs."
        ),
        "xai_limitation": (
            "Attention maps show where each model looked, not clinical or "
            "microbiological evidence of disease."
        ),
        "footer": (
            "Research prototype. Not reviewed by a radiologist. Not for "
            "diagnosis or treatment decisions."
        ),
    }


def _check_forbidden_phrases(text: str, ctx: str) -> None:
    if "confidence" in text.lower():
        raise ValueError(f"Forbidden 'confidence' wording in {ctx}: {text}")
    if "elevated tuberculosis probability" in text.lower():
        raise ValueError(f"Unsupported claim in {ctx}: {text}")


def _check_pct_vs_pp(text: str, ctx: str) -> None:
    bad = re.findall(r"[+-]\d+(?:\.\d+)?%", text)
    if bad:
        raise ValueError(
            f"Signed difference formatted as % instead of pp in {ctx}: {bad}"
        )


def _assert_single_model_consistency(m: ModelCaseResult) -> None:
    if m.above_cutoff != (m.calibrated_tb_prob >= m.active_cutoff):
        raise ValueError(f"{m.key}: above_cutoff disagrees with threshold")
    expected_margin = (m.calibrated_tb_prob - m.active_cutoff) * 100.0
    if abs(m.margin_pp - expected_margin) > 0.05:
        raise ValueError(f"{m.key}: margin_pp mismatch")
    if m.zones.peak_vs_mean_agree != (
        m.zones.peak_region == m.zones.highest_mean_lung_zone
    ):
        raise ValueError(f"{m.key}: peak_vs_mean_agree flag mismatch")
    _check_forbidden_phrases(m.reasoning_sentence, m.key)
    _check_pct_vs_pp(m.reasoning_sentence, m.key)
    if m.above_cutoff and "below validation cutoff" in m.reasoning_sentence:
        raise ValueError(f"{m.key}: above model described as below")
    if (
        not m.above_cutoff
        and "above validation cutoff" in m.reasoning_sentence
    ):
        raise ValueError(f"{m.key}: below model described as above")
    if m.occlusion is None:
        return
    for z, d_pp in m.occlusion.deltas_pp.items():
        if z in m.occlusion.post_occlusion_probs:
            p_occ = m.occlusion.post_occlusion_probs[z]
            exp_pp = (p_occ - m.calibrated_tb_prob) * 100.0
            if abs(d_pp - exp_pp) > 0.2:
                raise ValueError(
                    f"{m.key} occlusion {z}: sign mismatch {d_pp} != {exp_pp}"
                )


def assert_case_consistency(case: CaseResult) -> None:
    """Verify zero contradictions across votes, cutoffs, zones, and prose."""
    v = case.verdict
    expected_votes = sum(1 for m in case.models if m.above_cutoff)
    if v.models_above_cutoff != expected_votes:
        raise ValueError(
            f"Vote count mismatch: {v.models_above_cutoff} != {expected_votes}"
        )
    expected_50 = sum(1 for m in case.models if m.above_50pct)
    if v.models_above_50pct != expected_50:
        raise ValueError(
            f"Above-50% mismatch: {v.models_above_50pct} != {expected_50}"
        )
    if v.total_models != len(case.models):
        raise ValueError("total_models count mismatch")

    for k, sentence in case.summary_sentences.items():
        _check_forbidden_phrases(sentence, f"summary[{k}]")
        _check_pct_vs_pp(sentence, f"summary[{k}]")

    for m in case.models:
        _assert_single_model_consistency(m)
