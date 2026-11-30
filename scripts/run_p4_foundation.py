"""Phase 4 runner: embedding cache, zero-shot VLMs, linear probes, UMAP, FT."""

from __future__ import annotations

from pathlib import Path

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
    cfgs = sorted(Path("configs/approach3_foundation").glob("*.toml"))
    run_config_batch_local(cfgs, skip_completed=True)
    build_a3_summary(results)
    build_results_index(results)


if __name__ == "__main__":
    main()
