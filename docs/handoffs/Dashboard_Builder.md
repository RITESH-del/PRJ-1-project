# Handoff: Dashboard Engineer

Date: 2026-12-01  
Branch and last commit: `main` (Phase 1b dashboard skeleton)

## What changed
- Created offline static dashboard under `dashboard/`:
  - `dashboard/index.html` — self-contained HTML shell with KPI strip, five-approach comparison table, approach tabs (`A1`–`A5` + Calibration & Compare), live queue/status strip, verify/reproducibility panel, and interactive research claim checker.
  - `dashboard/styles.css` — color-blind safe (Okabe-Ito inspired) theme, responsive layout, high-contrast focus/badge styling.
  - `dashboard/app.js` — loads `../results/results_index.json` or inline `window.__TB_DASHBOARD_DATA__`, renders error cards for malformed/missing `metrics.json`, renders interactive SVGs for per-source AUC matrix, ROC overlay, reliability curves, and claim checks.
- Updated `src/tb_detection/core/tracking/registry.py`:
  - Added `build_results_index()` and `export_static_dashboard_html()` for single-file offline export.
- Updated `src/tb_detection/cli.py`:
  - Added `tb dashboard build` and `tb dashboard serve`.
- Added mock + error-card + offline export test in `tests/test_phase1b_dashboard.py`.

## Commands to reproduce
```bash
.venv/bin/python -m pytest tests/test_phase1b_dashboard.py -v
.venv/bin/tb dashboard build --results-dir results --dashboard-dir dashboard --export-html results/dashboard_export.html
```

## Result paths
- `dashboard/index.html`, `dashboard/styles.css`, `dashboard/app.js`
- `results/results_index.json`, `results/dashboard_export.html` (generated at runtime)

## Tests run (pytest, ruff, mypy) and outcome
- `black`, `ruff`, `flake8`, `mypy`: 0 errors.
- `pytest tests/test_phase1b_dashboard.py -q`: 1 passed.

## Open issues and blockers
- None; Playwright smoke check and Lighthouse accessibility >= 90 will be verified on real results at Phase 7.
