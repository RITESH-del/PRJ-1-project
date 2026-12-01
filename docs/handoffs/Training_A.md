# Handoff: Training Engineer A (Approach 1 Pooled)

Date: 2026-12-01  
Branch and last commit: `main` (Gate 2a verified)

## What changed
- Implemented `src/tb_detection/approaches/a1_pooled/suite.py`:
  - `generate_a1_configs()` covering model grid `1a`–`1f`, fine-tuning depth (`frozen`, `last2`, `last4`, `full`), loss (`ce_weighted`, `focal`, `label_smoothing`), augmentation (`none`, `clahe`, `scanner`, `clahe_scanner`), 5-seed (`s42`–`s46`) repeats, and TTA evaluation.
  - `run_a1_optuna()` running validation-only Optuna search (`n_trials=20`, `max_epochs=2` with `MedianPruner`) saved to `results/a1_pooled/optuna_studies.json`.
  - `build_a1_summary()` generating ranked leaderboards, 5-seed mean/std aggregates, and mandatory `< 90%` per-source alerts.
- Executed 38 Approach 1 runs on NVIDIA H200 MIG (`nvidia.com/mig-1g.18gb`).

## Commands to reproduce
```bash
.venv/bin/tb train --config configs/approach1_pooled/a1_convnext_tiny_best_s44.toml
.venv/bin/python scripts/run_p2_hpo_and_ablations.py
```

## Result paths
- `results/a1_pooled/<run_id>/{metrics.json,predictions.csv,curves.json,calibration.json,errors.json}` (38 runs)
- `results/a1_pooled/optuna_studies.json`, `results/a1_pooled/summary.json`

## Key findings (Honesty Rules enforced)
- **Best Pooled Run:** `a1_convnext_tiny_best_s44` — **98.30% accuracy (`0.9985` ROC-AUC)**.
- **Five-Seed Aggregates:** `convnext_tiny_best`: **97.47% ± 0.66%**; `dinov2_small_best`: **97.31% ± 0.46%**; `xrv_densenet121_best`: **92.70% ± 0.72%**.
- **Per-Source Inequality Flagged:** 37/38 pooled runs drop below 90% on `montgomery` or `shenzhen` while achieving >95% pooled accuracy via `nih` dominance (`89.7%` of dataset); only `a1_dinov2_small_best_s44` achieved >90% across all three cohorts (`90.5%` Montgomery, `98.8%` NIH, `90.4%` Shenzhen).

## Tests run and outcome
- `pytest`, `black --check`, `ruff`, `flake8`, `mypy`: 0 errors.
- Recompute verification on all 38 runs: `max_acc_diff = 0.000000000`.
