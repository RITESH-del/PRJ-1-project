"""Approach 1: Pooled multi-source upper-bound training and ablations."""

from tb_detection.approaches.a1_pooled.suite import (
    A1_MODEL_GRID,
    build_a1_summary,
    generate_a1_configs,
    run_a1_optuna,
)

__all__ = [
    "A1_MODEL_GRID",
    "build_a1_summary",
    "generate_a1_configs",
    "run_a1_optuna",
]
