# Handoff: Eval Engineer

Date: 2026-12-01  
Branch and last commit: `feat/eval` (integrated to `main` at Gate 1)

## What changed
- Created `src/tb_detection/core/eval/harness.py` (`evaluate_run`, `RunMetadata`):
  - Reads `predictions.csv` (`image_id, source, patient_id, split, label, prob_raw, prob_calibrated, fold_or_seed`), fits `TemperatureScaler` and `youden` + `sens95` thresholds strictly on `val` rows (`assert_no_test_leakage`), updates calibrated probabilities, computes overall and mandatory `per_source` metrics (`accuracy`, `balanced_accuracy`, `roc_auc`, `pr_auc`, `sensitivity`, `specificity`, `precision`, `f1`, `mcc`) with **95% patient-clustered bootstrap CIs**, computes `threshold_drift`, `calibration` (`ece_before/after`, `brier_before/after`, `temperature`), `curves.json`, `calibration.json`, and `errors.json` (top 20 FPs/FNs).
  - Supports `recompute=True` (`tb eval --run <dir> --recompute`) reproducing metrics from `predictions.csv` within `1e-6`.
- Froze Section 14 schema in `src/tb_detection/core/tracking/registry.py` (`REQUIRED_METRICS_KEYS`) and documented the frozen contract in `docs/results_schema.md`.
- Wired `tb eval --run` in `src/tb_detection/cli.py` and added end-to-end smoke + harness tests in `tests/test_phase1_foundation.py`.

## Commands to reproduce
```bash
.venv/bin/python -m pytest tests/test_phase1_foundation.py -v
```

## Result paths
- `src/tb_detection/core/eval/harness.py`
- `src/tb_detection/core/tracking/registry.py`
- `docs/results_schema.md`

## Tests run (pytest, ruff, mypy) and outcome
- Verified `black`, `ruff`, `flake8`, `mypy`, and end-to-end Gate 1 smoke test (`resnet18`, 1 epoch -> `predictions.csv` -> `evaluate_run` -> `build_results_index`).

## Assumptions made
- Default `n_bootstrap=200` (configurable up to `1000` in `[eval]`) for fast evaluation while preserving patient-cluster resampling.

## Open issues and blockers
- None; Section 14 schema is now frozen for Phase 1b (Dashboard Engineer) and Phases 2–6.
