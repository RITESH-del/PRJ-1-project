"""Approach 4: Privileged text supervision (image-only inference)."""

from tb_detection.approaches.a4_privileged.suite import (
    LEAKY_TOKENS,
    PrivilegedConfig,
    build_a4_subset_splits,
    build_a4_summary,
    build_clinical_text,
    predict_image_only,
    run_privileged_experiment,
)

__all__ = [
    "LEAKY_TOKENS",
    "PrivilegedConfig",
    "build_a4_subset_splits",
    "build_a4_summary",
    "build_clinical_text",
    "predict_image_only",
    "run_privileged_experiment",
]
