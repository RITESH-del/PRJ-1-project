"""Final GPU sprint: finish 7 A3 FT comparisons, then all A2 LOSO rotations."""

from __future__ import annotations

from pathlib import Path

from tb_detection.approaches.a2_loso.suite import build_a2_summary
from tb_detection.approaches.a3_foundation.suite import build_a3_summary
from tb_detection.core.tracking.k8s_runner import run_config_batch_local
from tb_detection.core.tracking.registry import build_results_index


def main() -> None:
    results = Path("results")
    c3 = Path("configs/approach3_foundation")
    a3_rem = [
        c3 / "a3_biomedclip_loso_montgomery_full_s42.toml",
        c3 / "a3_biomedclip_loso_nih_full_s42.toml",
        c3 / "a3_xrv_pc_loso_montgomery_full_s42.toml",
        c3 / "a3_xrv_pc_loso_nih_full_s42.toml",
        c3 / "a3_xrv_chex_loso_nih_full_s42.toml",
        c3 / "a3_xrv_all_loso_montgomery_full_s42.toml",
        c3 / "a3_xrv_all_loso_nih_full_s42.toml",
    ]
    run_config_batch_local(
        [p for p in a3_rem if p.is_file()], skip_completed=True
    )
    build_a3_summary(results)
    build_results_index(results)

    c2 = Path("configs/approach2_loso")
    a2_all = sorted(c2.glob("*.toml"))
    a2_base = [p for p in a2_all if "_baseline_" in p.name]
    a2_xrv = [
        p for p in a2_all if "_xrv_dn121_" in p.name and p not in a2_base
    ]
    a2_dino = [p for p in a2_all if "_dinov2s_" in p.name and p not in a2_base]
    run_config_batch_local(a2_base + a2_xrv + a2_dino, skip_completed=True)
    build_a2_summary(results)
    build_results_index(results)


if __name__ == "__main__":
    main()
