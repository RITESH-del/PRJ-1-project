"""Phase 3 runner: all Approach 2 LOSO rotations and Techniques 1-8."""

from __future__ import annotations

from pathlib import Path

from tb_detection.approaches.a2_loso.suite import build_a2_summary
from tb_detection.core.tracking.k8s_runner import run_config_batch_local


def main() -> None:
    cfgs = sorted(Path("configs/approach2_loso").glob("*.toml"))
    run_config_batch_local(cfgs, skip_completed=True)
    build_a2_summary(Path("results"))


if __name__ == "__main__":
    main()
