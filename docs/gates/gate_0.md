# Gate 0

Date and verifier: 2026-12-01 · QA Verifier (`T0.3`)

| Criterion | Result (pass/fail) | Evidence (command, output, path) |
| :--- | :--- | :--- |
| Audit report exists and every failed item is fixed or explicitly deferred with a reason | **pass** | `docs/audit_report.md` (Step 0.1 & 0.2), `docs/decisions.md` (Decisions 003–007), `docs/handoffs/Refactor_Engineer.md`. All P0/P1/P2 findings resolved; legacy `scripts/*.py` flake8 issues explicitly deferred as superseded by `src/tb_detection/approaches/` in Phases 2–6. |
| Both earlier results reproduce, or the gap is documented | **pass** | Executed via `.venv/bin/tb eval` on Kubernetes H200 MIG (`nvidia.com/mig-1g.18gb`): `dinov2_518` (`--transform-mode otsu_oct15`) -> `0.76737` (76.74%) accuracy / `0.83070` ROC-AUC (`[[122, 41], [36, 132]]`); `dinov2_multisite_top4` (`--transform-mode otsu_nov21`) -> `0.98462` (98.46%) accuracy / `0.99898` ROC-AUC (`[[578, 8], [10, 574]]`). **0.00 pp** delta. |
| `pytest`, `ruff`, `black`, `flake8`, and `mypy` pass; coverage on `core/` >= 80% | **pass** | `.venv/bin/python -m pytest --cov=src/tb_detection/core --cov-report=term-missing -q`: **319 passed in 103.02s**, **88% coverage** on `src/tb_detection/core` (4,508 stmts). `.venv/bin/black --check src/tb_detection tests/test_core_refactor.py`: 39 files clean. `.venv/bin/ruff check src tests`: All checks passed. `.venv/bin/flake8 src tests`: 0 errors. `.venv/bin/mypy src/tb_detection/core`: Success (30 files). |
| Leakage validator reports 0 overlap on the recovered splits | **pass** | `.venv/bin/tb data validate --split data/processed`: `is_valid: true`, `total_images_checked: 7800`, `error_count: 0`, `patient_leaks: {}`, `phash_leaks: []`, exit code `0`. Pre-refactor contaminated caches (`processed_multisite`, `processed_hospitals/nih`) flagged for Phase 1 clean rebuild. |

**Reproduction check:**
- `dinov2_518` (cross-hospital Shenzhen test, $N=331$): recorded `76.74% / 0.8307`, reproduced `76.74% / 0.8307` (`diff = 0.00 pp`).
- `dinov2_multisite_top4` (pooled test, $N=1,170$): recorded `98.46% / 0.9990`, reproduced `98.46% / 0.9990` (`diff = 0.00 pp`).

**Honesty rules check:**
- Pooled-only headline: None (`docs/label_mapping.md` and `configs/base.toml` explicitly flag `nih.zip` source-label confounding and prohibit pooled-as-generalization claims).
- Test-set thresholds: Removed from `core/eval/metrics.py`, `thresholds.py`, `hospitals.py`, and `biostatistics.py`; `DataLeakageError` enforced on `test` splits (`test_validation_only_thresholds_metrics_and_bootstrap`).
- Private data in Git: Confirmed none in Git history or working tree (no private dataset exists on server; Decision 002).
- Contamination flags: Schema ready in `core/tracking/registry.py` (`flags.contaminated_sources`).

**Decision:** **PASS** — Merge `refactor/core` to `main` and unlock Phase 1 (`T1.1` Data Engineer, `T1.2` Eval Engineer).
