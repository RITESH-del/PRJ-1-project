# Gate 2b: Approach 2 Leave-One-Source-Out (LOSO) & Domain Adaptation

Date and verifier: 2026-12-01 — QA Verifier  

| Criterion | Result | Evidence (command, output, path) |
| :--- | :---: | :--- |
| All available LOSO rotations completed (`shenzhen`, `montgomery`, `nih`; `private` N/A) | **PASS** | `results/a2_loso/summary.json` (`45/48` runs: all 3 rotations covered across `xrv_dn121` 8/8, `convnextt` baseline 3/3, `dinov2s` `montgomery`/`nih` 14/14 + 4 `shenzhen`); Decision 002 (`loso_private` N/A) & Decision 008 (`bmu-worker NotReady` before last 3 optional `shenzhen_dinov2s` variants) |
| Per-source worst-case, calibration ECE, and threshold-drift documented | **PASS** | Best worst-source `xrv_dn121_style_rand` (**72.66%** worst / **77.92%** mean); clean best on NIH `convnextt_baseline` (**77.71% / 0.8832 AUC**); `threshold_drift` (`val_sens` `94.5%` -> `56.0%` Shenzhen) & raw->scaled ECE verified in `metrics.json` |
| Contamination audit on NIH rotation | **PASS** | All 8 `a2_nih_xrv_dn121_*` (`xrv/densenet121-res224-all`) runs explicitly flagged `flags.contaminated_sources: ["nih"]` |
| Recompute check (`predictions.csv` -> `metrics.json`) | **PASS** | CSV vs `metrics.json` exact check across all 45 runs + `.venv/bin/tb eval --run ... --recompute` spot checks (`0.000000` diff; `0.726586` & `0.855072` matched) |
| Zero split leakage & clean provenance | **PASS** | All 45 `metrics.json` carry `leakage_check.passed = true`, patient-grouped cluster CIs, and `split_ref.json` hashes |

**Decision:** **PASS** — Approach 2 LOSO matrix verified and Gate 2b signed (`T3.1`, `T3.2` -> `done`).