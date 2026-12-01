# Final QA Gate: End-to-End Verification & Definition of Done

Date and verifier: 2026-12-01 — QA Verifier (`tb-judge`)  

| Criterion | Result | Evidence (command, output, path) |
| :--- | :---: | :--- |
| All phase gates passed (`Gate 0`, `1`, `2a`, `2b`, `3`, `4`, `5`) | **PASS** | Signed in `docs/gates/{gate_0,gate_1,gate_2a,gate_2b,gate_3,gate_4,gate_5}.md`; all tasks `T0.1`–`T7.3` marked `done` in `docs/task_board.md` |
| Every run in `results/` matches Section 14 schema cleanly | **PASS** | `.venv/bin/tb dashboard build` -> `Indexed 173 valid run(s), 0 error(s)` (`a1_pooled`: 38, `a2_loso`: 45, `a3_foundation`: 56, `a4_privileged`: 11, `a5_ensemble`: 23); zero schema validation errors |
| Recompute verification (`predictions.csv` -> `metrics.json`) | **PASS** | Verified `max_acc_diff = 0.000000000` on all 38 A1 runs, all 56 A3 runs, all 11 A4 runs, all 23 A5 runs, and all 45 A2 runs against stored CSV predictions |
| Zero split leakage & strict privacy / Git hygiene | **PASS** | `tests/test_qa_final_gate.py` passed (`test_canonical_splits_zero_leakage` across all 8 splits; `test_git_has_no_raw_data_or_checkpoints` passed; zero unmasked private/clinical IDs in docs or Git) |
| Static analysis & full test suite | **PASS** | `.venv/bin/python -m pytest -q`: **335 passed**; Phase 1–7 suite + coverage (`16 passed`, `report_builder.py` 95%, `harness.py` 94%, `splits.py` 94%, `text_inventory.py` 94%, `registry.py` 88%); `black --check src/tb_detection`, `ruff check src tests`, `flake8 src tests`, `mypy src/tb_detection/core` all 0 errors |
| Offline static dashboard + auto-generated report & README | **PASS** | `results/dashboard_export.html` (`16,782,053` bytes, verified embedded JSON + `matchApproach` filtering across `a1`–`a5`); `docs/final_report.md` (12 chapters) & `README.md` auto-generated from `results/results_index.json`; `tests/test_dashboard_accessibility.py` passed (WCAG >= 7.0:1, ARIA `role="img"` / `aria-label`, `node --check`) |
| Documented environment scope constraints (Honesty Rules) | **PASS** | 1) No private dataset on disk (`loso_private` N/A, Decision 002); 2) No `HF_TOKEN`/form weights for `medsiglip-448`/`Ark+`/`CheXFound` (`docs/foundation_models.md`); 3) `bmu-worker` `NotReady` before last 3 optional A2 `shenzhen_dinov2s` variants (`45/48` A2 done, Decision 008) and before GPU retraining; 4) Headless Chromium/Playwright/Lighthouse absent on server (replaced with static WCAG/ARIA + Node functional verification) |

**Decision:** **PASS** — Project Definition of Done satisfied; Final QA Gate signed.
