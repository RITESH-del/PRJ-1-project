"""Phase 2 remainder: validation-only Optuna + ablations + 5-seed + TTA."""

from __future__ import annotations

import json
from pathlib import Path

from tb_detection.approaches.a1_pooled.suite import (
    build_a1_summary,
    run_a1_optuna,
)
from tb_detection.core.tracking.k8s_runner import run_config_batch_local


def main() -> None:
    results = Path("results")
    opt_path = results / "a1_pooled" / "optuna_studies.json"
    if not opt_path.is_file():
        studies = {
            "convnext_tiny": run_a1_optuna(
                Path("configs/approach1_pooled/a1_1d_convnext_tiny_s42.toml"),
                n_trials=20,
                max_epochs=2,
                max_train_samples=2400,
            ),
            "dinov2_small": run_a1_optuna(
                Path("configs/approach1_pooled/a1_1b_dinov2_small_s42.toml"),
                n_trials=20,
                max_epochs=2,
                max_train_samples=2400,
            ),
        }
        opt_path.parent.mkdir(parents=True, exist_ok=True)
        opt_path.write_text(
            json.dumps(studies, indent=2) + "\n", encoding="utf-8"
        )

    cfgs = sorted(Path("configs/approach1_pooled").glob("*.toml"))
    run_config_batch_local(cfgs, skip_completed=True)
    build_a1_summary(results)


if __name__ == "__main__":
    main()
