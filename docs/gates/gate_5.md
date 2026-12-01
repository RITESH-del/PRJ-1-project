# Gate 5: Approach 5 Ensembles & Stacking

Date and verifier: 2026-12-01 — QA Verifier  

| Criterion | Result | Evidence (command, output, path) |
| :--- | :---: | :--- |
| All 6 ensemble families (`E1`–`E6`) built from saved predictions/caches with zero test leakage | **PASS** | `results/a5_ensemble/summary.json` (`23` runs across `pooled` `E1`–`E5`, `loso_shenzhen` `E1`–`E6`, `loso_montgomery` `E1`–`E6`, `loso_nih` `E1`–`E6`; `xrv_all` strictly excluded from `E5` and `loso_nih`) |
| Paired bootstrap significance & diversity metrics recorded | **PASS** | `member_weights.json` & `diversity.json` in all `a5_*` runs; on pooled, `E4_stacking` (`98.12% / 0.9984` AUC, `+0.001778` CI `[0.000673, 0.00331]`), `E1`, & `E2` achieve `significant_improvement: true`; on LOSO Montgomery `E6` hits **81.16% / 0.9110 AUC** |
| Calibration improvement verified | **PASS** | `ece_before -> ece_after`: `pooled E4` `0.0149 -> 0.0081`; `pooled E3` `0.2314 -> 0.0067`; `loso_nih E3` `0.0782 -> 0.0282` |
| Recompute check (`predictions.csv` -> `metrics.json`) | **PASS** | `evaluate_run(..., recompute=True)` across all 23 A5 runs yielded `max_acc_diff = 0.000000000` |
| Honesty rules check (no test tuning, negative/neutral LOSO deltas reported) | **PASS** | All `E1`–`E4` stacking/blend weights fit strictly on `val`; honest negative `auc_delta` on LOSO NIH/Shenzhen multi-family dilution preserved |

**Decision:** **PASS** — Approach 5 ensemble matrix verified and Gate 5 signed (`T6.1`, `T6.2` -> `done`).