# Gate 2a: Approach 1 Pooled Multi-Source Classification

Date and verifier: 2026-12-01 — QA Verifier  

| Criterion | Result | Evidence (command, output, path) |
| :--- | :---: | :--- |
| Pooled >= 95% target reached | **PASS** | `a1_convnext_tiny_best_s44`: **98.30%** acc / **0.9985** ROC-AUC; 5-seed means `97.47% ± 0.66%` (`convnext_tiny_best`) and `97.31% ± 0.46%` (`dinov2_small_best`) in `results/a1_pooled/summary.json` |
| Existing DINOv2 & ConvNeXt results reproduced under leak-free harness | **PASS** | `a1_1b_dinov2_small_s42` achieves **97.76% / 0.9918** and `a1_1d_convnext_tiny_s42` achieves **96.14% / 0.9949** (`results/a1_pooled/`), consistent with Nov 21 pooled performance once exact/pHash & patient groups are de-leaked |
| Config regeneration + 1-command reproduction | **PASS** | All 38 runs carry `configs/approach1_pooled/*.toml` provenance and run via `.venv/bin/tb train --config <toml>` |
| Recompute check (`predictions.csv` -> `metrics.json`) | **PASS** | `evaluate_run(..., recompute=True)` across all 38 A1 runs yielded `max_acc_diff = 0.000000000` |
| Honesty rules check (per-source flags, no test leakage, no private Git data) | **PASS** | 37/38 runs flag `< 90%` `shenzhen`/`montgomery` accuracy cleanly; Optuna HPO used `val_only` |

**Decision:** **PASS** — Approach 1 pooled upper bound established across 38 runs; Gate 2a signed.
