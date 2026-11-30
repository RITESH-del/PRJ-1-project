"""Approach 5: Reproducible ensembles and stacking (E1-E6)."""

from tb_detection.approaches.a5_ensemble.suite import (
    build_a5_summary,
    compute_pairwise_diversity,
    greedy_forward_select,
    run_a5_suite,
    run_embedding_gbdt_ensemble,
    run_prediction_ensemble,
)

__all__ = [
    "build_a5_summary",
    "compute_pairwise_diversity",
    "greedy_forward_select",
    "run_a5_suite",
    "run_embedding_gbdt_ensemble",
    "run_prediction_ensemble",
]
