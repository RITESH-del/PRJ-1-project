"""Approach 3: Chest X-ray foundation model benchmarking."""

from tb_detection.approaches.a3_foundation.suite import (
    A3_FOUNDATION_MODELS,
    A3_VLM_PROMPTS,
    build_a3_summary,
    compute_umap_analysis,
    extract_manifest_embeddings,
    generate_a3_configs,
    run_linear_probe,
    run_zero_shot_vlm,
)

__all__ = [
    "A3_FOUNDATION_MODELS",
    "A3_VLM_PROMPTS",
    "build_a3_summary",
    "compute_umap_analysis",
    "extract_manifest_embeddings",
    "generate_a3_configs",
    "run_linear_probe",
    "run_zero_shot_vlm",
]
