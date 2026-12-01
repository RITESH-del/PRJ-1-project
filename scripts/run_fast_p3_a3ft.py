"""Fast GPU sprint 2: A2 LOSO (all 3 rotations, Techniques 1-8) + A3 FT."""

from __future__ import annotations

from pathlib import Path

from tb_detection.approaches.a2_loso.suite import build_a2_summary
from tb_detection.approaches.a3_foundation.suite import build_a3_summary
from tb_detection.core.tracking.k8s_runner import run_config_batch_local
from tb_detection.core.tracking.registry import build_results_index


def main() -> None:
    results = Path("results")
    c2 = Path("configs/approach2_loso")
    # Priority: baselines -> XRV techniques (224px fast) -> DINOv2 techs
    a2_all = sorted(c2.glob("*.toml"))
    a2_base = [p for p in a2_all if "_baseline_" in p.name]
    a2_xrv = [
        p for p in a2_all if "_xrv_dn121_" in p.name and p not in a2_base
    ]
    a2_dino = [p for p in a2_all if "_dinov2s_" in p.name and p not in a2_base]
    run_config_batch_local(a2_base + a2_xrv + a2_dino, skip_completed=True)
    build_a2_summary(results)

    # Key Approach 3 fine-tuning comparisons across pooled & LOSO rotations
    c3 = Path("configs/approach3_foundation")
    a3_all = sorted(c3.glob("*.toml"))
    a3_pri = [
        p
        for p in a3_all
        if any(
            tag in p.name
            for tag in ("xrv_chex", "xrv_pc", "biomedclip", "xrv_all")
        )
    ]
    run_config_batch_local(a3_pri, skip_completed=True)
    build_a3_summary(results)
    build_results_index(results)


if __name__ == "__main__":
    main()
