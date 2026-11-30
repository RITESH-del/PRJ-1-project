# Gate 1

Date and verifier: 2026-12-01 · QA Verifier (`T1.3`)

| Criterion | Result (pass/fail) | Evidence (command, output, path) |
| :--- | :--- | :--- |
| Manifest, split files, and dedup report exist for all sources | **pass** | `data/v2/manifest.parquet` (7,800 unique deduplicated images), `data/v2/dedup_report.csv` (2 pHash clusters clustered into same splits), `docs/text_availability.md`, and 8 split files (`pooled_s42..s46`, `loso_shenzhen_s42`, `loso_montgomery_s42`, `loso_nih_s42`) in `data/v2/splits/`. Private dataset marked N/A per Decision 002. |
| Leakage validator passes on every split scheme | **pass** | `build_split_file()` runs `validate_split_ref()` after generating each split; all 8 real split schemes returned `validator.passed: true`, `patient_overlap: 0`, `duplicate_overlap: 0`. |
| Smoke-test run trains, evaluates, and writes valid `metrics.json` end to end | **pass** | `tests/test_phase1_foundation.py::test_gate1_end_to_end_smoke_train_and_eval` trained `resnet18` for 1 epoch, wrote `predictions.csv`, ran `evaluate_run()` producing Section 14 `metrics.json`, `curves.json`, `calibration.json`, `errors.json`, and verified `build_results_index()` with 0 schema errors. |
| Unit tests cover splitter, validator, metrics, and calibration code | **pass** | `.venv/bin/python -m pytest -q`: **323 passed in 88.86s**; `black --check`, `ruff check src tests`, `flake8 src tests`, and `mypy src/tb_detection/core` (33 files) all pass with 0 errors. |

**Honesty rules check:**
- Pooled-only headline: None (`loso_*` and `pooled_*` split references cleanly separated).
- Test-set thresholds: Temperature scaling and Youden/`sens95` thresholds selected strictly on `val` rows in `harness.py`.
- Private data in Git: Confirmed none; `data/v2/` excluded via `/data/` in `.gitignore`.
- Text leakage audit: `docs/text_availability.md` flags and excludes `findings_tb` and label-leaking `findings` columns.

**Decision:** **PASS** — Section 14 schema frozen (`docs/results_schema.md`); unlock Phase 1b (`Dashboard Engineer`), Phase 2 (`Approach 1`), and Phase 3 (`Approach 2`).
