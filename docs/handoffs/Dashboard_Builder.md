# Handoff: Dashboard Engineer (Phase 7 Real Results Integration)

Date: 2026-12-01  
Branch and last commit: `main` (Phase 7 real-results dashboard)

## What changed
- Built production `results/results_index.json` (**173 valid runs**, **0 errors** across all 5 approaches: `a1_pooled`: 38, `a2_loso`: 45, `a3_foundation`: 56, `a4_privileged`: 11, `a5_ensemble`: 23) and self-contained offline bundle `results/dashboard_export.html` (`16.78 MB` including inline `<script id="embedded-data">`).
- Updated `src/tb_detection/core/tracking/registry.py` to emit `test_sources` and `calibration` summaries in `results_index.json` so report and dashboard panels display real scheme/calibration/source breakdowns cleanly.

## Commands to reproduce
```bash
.venv/bin/tb dashboard build --results-dir results --dashboard-dir dashboard --export-html results/dashboard_export.html
.venv/bin/tb dashboard serve --results-dir results --dashboard-dir dashboard --port 8050
```

## Result paths
- `dashboard/{index.html,styles.css,app.js}`
- `results/results_index.json` (`173` valid runs, `0` errors)
- `results/dashboard_export.html` (`16,782,053` bytes, offline single-file HTML)

## Tests & acceptance verification
- `tests/test_phase1b_dashboard.py`: passed (mock 5-approach build, malformed-run error card, offline HTML bundling).
- `tests/test_dashboard_accessibility.py`: passed (WCAG AA/AAA contrast >= 7.0:1, semantic landmarks, `role="img"` + `aria-label` on charts, `node --check dashboard/app.js`).
- Node functional verification against `results/results_index.json` & `results/dashboard_export.html`: confirmed `<script id="embedded-data">` payload and `matchApproach()` filtering (`a1: 38`, `a2: 45`, `a3: 56`, `a4: 11`, `a5: 23`).
- Environment note: headless `chromium` / `playwright` / `lighthouse` binaries are not installed on this headless server, so automated browser DOM/Lighthouse scoring was substituted by static WCAG + ARIA + Node JS functional checks.
