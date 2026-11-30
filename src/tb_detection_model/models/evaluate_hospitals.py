"""Compatibility shim for ``tb_detection.core.eval.hospitals``."""

from __future__ import annotations

from tb_detection.core.eval.hospitals import (
    HOSPITAL_DISPLAY_NAMES,
    HOSPITAL_SOURCES,
    LOHO_FOLD_CONFIGS,
    HospitalMetrics,
    OperatingPointMetrics,
    compute_loho_cross_validation,
    evaluate_independent_hospitals,
    evaluate_single_hospital,
    resolve_hospital_source,
    run_and_save_benchmarks,
    search_optimal_threshold,
)

__all__ = [
    "HOSPITAL_DISPLAY_NAMES",
    "HOSPITAL_SOURCES",
    "HospitalMetrics",
    "LOHO_FOLD_CONFIGS",
    "OperatingPointMetrics",
    "compute_loho_cross_validation",
    "evaluate_independent_hospitals",
    "evaluate_single_hospital",
    "resolve_hospital_source",
    "run_and_save_benchmarks",
    "search_optimal_threshold",
]
