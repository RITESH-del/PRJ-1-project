# Handoff: Report Writer (Phase 7 Final Report & README)

Date: 2026-12-01  
Branch and last commit: `main` (Phase 7 auto-generated documentation)

## What changed
- Updated `src/tb_detection/core/eval/report_builder.py` so top-level `scheme`, `test_sources`, and fallback `calibration` metadata from `results/results_index.json` render cleanly across all tables, `_best_clean_cross_site`, and `update_readme_results`.
- Generated `docs/final_report.md` (all 12 Section 16.1 chapters) and refreshed `README.md` (`<!-- BEGIN AUTO RESULTS -->` ... `<!-- END AUTO RESULTS -->`) strictly from `results/results_index.json` via `.venv/bin/tb report`. Zero hand-typed metrics.

## Commands to reproduce
```bash
.venv/bin/tb report --results-dir results --out docs/final_report.md --readme README.md
```

## Result paths
- `docs/final_report.md` (293 lines, 12 Section 16.1 chapters)
- `README.md` (auto-generated cross-approach table updated cleanly)

## Tests run and outcome
- `tests/test_report_builder.py`: verified Section 16.1 chapters, contamination flags, and README marker replacement.
- Read full `docs/final_report.md` and `README.md` to confirm zero `None`/`N/A` placeholders, real calibration ECE transitions (`0.017->0.009`), and honest `<90%` / `CONTAM:nih` flags.
