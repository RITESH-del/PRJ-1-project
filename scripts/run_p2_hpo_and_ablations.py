"""Phase 2 remainder: validation-only Optuna + ablations + 5-seed + TTA."""

from __future__ import annotations

import json
from pathlib import Path

from tb_detection.approaches.a1_pooled.suite import (
    A1_MODEL_GRID,
    _base_payload,
    build_a1_summary,
    run_a1_optuna,
    write_experiment_toml,
)
from tb_detection.core.tracking.k8s_runner import run_config_batch_local

_SPEC_BY_KEY = {s.key: s for s in A1_MODEL_GRID}


def _apply_optuna_to_5seed_configs(
    studies: dict[str, dict[str, object]],
) -> None:
    """Update best_s42..46 and TTA TOMLs with validation-selected params."""
    mapping = (
        ("convnext_tiny", _SPEC_BY_KEY["1d_convnext_tiny"]),
        ("dinov2_small", _SPEC_BY_KEY["1b_dinov2_small"]),
    )
    cfg_dir = Path("configs/approach1_pooled")
    for name, spec in mapping:
        st = studies.get(name)
        if not isinstance(st, dict):
            continue
        bp = st.get("best_params")
        if not isinstance(bp, dict):
            continue
        lr = float(bp["learning_rate"])
        bb_lr = lr * float(bp["backbone_ratio"])
        wd = float(bp["weight_decay"])
        aug = str(bp["augmentation"])
        tag = spec.key.split("_", 1)[1]
        for seed in range(42, 47):
            rid = f"a1_{tag}_best_s{seed}"
            p = _base_payload(spec, run_id=rid, seed=seed, epochs=7)
            p.update(
                learning_rate=lr,
                backbone_lr=bb_lr,
                weight_decay=wd,
                augmentation=aug,
            )
            write_experiment_toml(cfg_dir / f"{rid}.toml", p)
        rid_tta = f"a1_{tag}_best_tta_s42"
        p_tta = _base_payload(
            spec, run_id=rid_tta, seed=42, use_tta=True, epochs=7
        )
        p_tta.update(
            learning_rate=lr,
            backbone_lr=bb_lr,
            weight_decay=wd,
            augmentation=aug,
        )
        write_experiment_toml(cfg_dir / f"{rid_tta}.toml", p_tta)


def main() -> None:
    results = Path("results")
    opt_path = results / "a1_pooled" / "optuna_studies.json"
    studies: dict[str, dict[str, object]] = (
        json.loads(opt_path.read_text(encoding="utf-8"))
        if opt_path.is_file()
        else {}
    )
    opt_specs = (
        (
            "convnext_tiny",
            Path("configs/approach1_pooled/a1_1d_convnext_tiny_s42.toml"),
            20,
        ),
        (
            "dinov2_small",
            Path("configs/approach1_pooled/a1_1b_dinov2_small_s42.toml"),
            20,
        ),
    )
    for name, cfg_p, n_tr in opt_specs:
        if name in studies:
            continue
        studies[name] = run_a1_optuna(
            cfg_p, n_trials=n_tr, max_epochs=2, max_train_samples=2000
        )
        opt_path.parent.mkdir(parents=True, exist_ok=True)
        opt_path.write_text(
            json.dumps(studies, indent=2) + "\n", encoding="utf-8"
        )

    _apply_optuna_to_5seed_configs(studies)

    # Run remaining baselines -> 5-seed best -> ablations sequentially
    all_cfgs = sorted(Path("configs/approach1_pooled").glob("*.toml"))
    priority = [c for c in all_cfgs if "_1" in c.name]
    seeds = [c for c in all_cfgs if "_best_" in c.name]
    abls = [c for c in all_cfgs if c not in priority and c not in seeds]
    run_config_batch_local(priority + seeds + abls, skip_completed=True)
    build_a1_summary(results)


if __name__ == "__main__":
    main()
