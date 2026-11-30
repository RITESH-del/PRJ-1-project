"""Compatibility shim for ``tb_detection.core.eval.biostatistics``."""

from __future__ import annotations

from tb_detection.core.eval.biostatistics import (
    FORBIDDEN_TUNING_SPLITS,
    CalibrationBin,
    CalibrationCurveResult,
    ClinicalEvaluationReport,
    ClinicalThresholdLock,
    ConfidenceInterval,
    DataLeakageError,
    TemperatureScaler,
    assert_no_test_leakage,
    compute_bootstrap_calibration,
    compute_delong_ci,
    compute_delong_structural_components,
    compute_diagnostic_wilson_intervals,
    compute_patient_bootstrap_ci,
    compute_wilson_score_interval,
    delong_roc_test,
    delong_roc_variance,
    evaluate_with_clinical_biostatistics,
)

__all__ = [
    "CalibrationBin",
    "CalibrationCurveResult",
    "ClinicalEvaluationReport",
    "ClinicalThresholdLock",
    "ConfidenceInterval",
    "DataLeakageError",
    "FORBIDDEN_TUNING_SPLITS",
    "TemperatureScaler",
    "assert_no_test_leakage",
    "compute_bootstrap_calibration",
    "compute_delong_ci",
    "compute_delong_structural_components",
    "compute_diagnostic_wilson_intervals",
    "compute_patient_bootstrap_ci",
    "compute_wilson_score_interval",
    "delong_roc_test",
    "delong_roc_variance",
    "evaluate_with_clinical_biostatistics",
]
