# Gate 4: Approach 4 Privileged Structured-Text Supervision

Date and verifier: 2026-12-01 — QA Verifier  

| Criterion | Result | Evidence (command, output, path) |
| :--- | :---: | :--- |
| Text inventory & leakage exclusion documented | **PASS** | `docs/text_availability.md` + `LEAKY_TOKENS` enforcement excluding `findings` and `findings_tb`; `nih` excluded without imputation (`800`-scan covered cohort) |
| With-text vs without-text comparison with CIs | **PASS** | `results/a4_privileged/summary.json`: `pooled` `+0.0012 [-0.0129, +0.0165]`, `loso_shenzhen` `-0.0036 [-0.0058, -0.0018]`, `loso_montgomery` `-0.0013 [-0.0038, +0.0005]` |
| Image-only inference verified without text input | **PASS** | `predict_image_only()` executes image checkpoint with zero text branch (`tests/test_phase4_5_6_approaches.py::test_a4_clinical_text_non_leaking_and_image_only_inference` passed) |
| Recompute check (`predictions.csv` -> `metrics.json`) | **PASS** | `evaluate_run(..., recompute=True)` across all 11 A4 runs yielded `max_acc_diff = 0.000000000` |
| Honesty rules check (no fabricated text, no private data, clean Git) | **PASS** | Clean demographic templates (`age`, `sex`) only; negative/neutral cross-site deltas honestly reported |

**Decision:** **PASS** — Gate 4 signed.
