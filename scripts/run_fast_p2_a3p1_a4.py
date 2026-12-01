"""Fast GPU sprint 1: A1 key ablations + A3 cache/ZS/LP/UMAP + all A4."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tb_detection.approaches.a1_pooled.suite import build_a1_summary
from tb_detection.approaches.a3_foundation.suite import (
    A3_FOUNDATION_MODELS,
    build_a3_summary,
    compute_umap_analysis,
    extract_manifest_embeddings,
    run_linear_probe,
    run_zero_shot_vlm,
)
from tb_detection.core.tracking.k8s_runner import run_config_batch_local
from tb_detection.core.tracking.registry import build_results_index


def main() -> None:
    # 1. Non-duplicate A1 ablations (depth, loss, aug)
    c1 = Path("configs/approach1_pooled")
    abl_names = [
        "a1_convnext_tiny_depth_frozen_s42.toml",
        "a1_convnext_tiny_depth_last2_s42.toml",
        "a1_convnext_tiny_depth_last4_s42.toml",
        "a1_convnext_tiny_loss_focal_s42.toml",
        "a1_convnext_tiny_loss_label_smoothing_s42.toml",
        "a1_convnext_tiny_aug_none_s42.toml",
        "a1_convnext_tiny_aug_scanner_s42.toml",
        "a1_convnext_tiny_aug_clahe_scanner_s42.toml",
        "a1_dinov2_small_depth_frozen_s42.toml",
        "a1_dinov2_small_depth_last2_s42.toml",
        "a1_dinov2_small_depth_full_s42.toml",
        "a1_dinov2_small_loss_focal_s42.toml",
        "a1_dinov2_small_aug_none_s42.toml",
        "a1_dinov2_small_aug_clahe_scanner_s42.toml",
    ]
    run_config_batch_local([c1 / n for n in abl_names], skip_completed=True)
    build_a1_summary(Path("results"))

    # 2. A3 embedding cache + Zero-Shot + Linear Probes + UMAP
    results = Path("results")
    cache_dir = results / "a3_foundation" / "_cache"
    pooled_ref = Path("data/v2/splits/pooled_s42/split_ref.json")
    splits = (
        ("pooled", pooled_ref),
        (
            "loso_shenzhen",
            Path("data/v2/splits/loso_shenzhen_s42/split_ref.json"),
        ),
        (
            "loso_montgomery",
            Path("data/v2/splits/loso_montgomery_s42/split_ref.json"),
        ),
        ("loso_nih", Path("data/v2/splits/loso_nih_s42/split_ref.json")),
    )
    for spec in A3_FOUNDATION_MODELS:
        cache_p = extract_manifest_embeddings(
            spec, pooled_ref, cache_dir / f"{spec.tag}.npz"
        )
        for sp_name, sp_path in splits:
            if spec.is_vlm:
                zs_id = f"a3_{spec.tag}_{sp_name}_zeroshot_s42"
                if not (
                    results / "a3_foundation" / zs_id / "metrics.json"
                ).is_file():
                    run_zero_shot_vlm(
                        spec, sp_path, cache_p, results, run_id=zs_id
                    )
            lp_id = f"a3_{spec.tag}_{sp_name}_linprobe_s42"
            if not (
                results / "a3_foundation" / lp_id / "metrics.json"
            ).is_file():
                run_linear_probe(spec, sp_path, cache_p, results, run_id=lp_id)

    compute_umap_analysis(
        cache_dir, results / "a3_foundation" / "umap_embeddings.json"
    )
    build_a3_summary(results)

    # 3. Complete Approach 4 suite (800-scan subset)
    subprocess.run(
        [sys.executable, "scripts/run_p5_privileged.py"], check=True
    )
    build_results_index(results)


if __name__ == "__main__":
    main()
