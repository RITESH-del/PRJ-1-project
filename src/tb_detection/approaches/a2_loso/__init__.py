"""Approach 2: Leave-One-Source-Out (LOSO) cross-site generalization."""

from tb_detection.approaches.a2_loso.suite import (
    LOSO_BACKBONES,
    LOSO_ROTATIONS,
    LOSO_TECHNIQUES,
    build_a2_summary,
    generate_a2_configs,
)

__all__ = [
    "LOSO_BACKBONES",
    "LOSO_ROTATIONS",
    "LOSO_TECHNIQUES",
    "build_a2_summary",
    "generate_a2_configs",
]
