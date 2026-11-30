# Handoff: Code Auditor

Date: 2026-12-01  
Branch and last commit: `audit/phase0` (branched from `recover/nov-work` at `0eef922`; this commit adds `docs/artifacts.md`, `docs/audit_report.md`, `docs/handoffs/Code_Auditor.md`)

## What changed
- Recovered all Nov 1–23 source code, 17 scripts (`scripts/*.py`, previously hidden by `/scripts/` in `.gitignore`), 16 new test suites, `streamlit_app.py`, governance docs (`CONTEXT.md`, `project-management/`), and metrics/markdown reports (`reports/`) onto branch `recover/nov-work` across 5 conventional commits (`f1bd6ff`, `45f79e8`, `6194a31`, `d43f799`, `0eef922`).
- Updated `.gitignore` to track `scripts/` while ignoring `reports/**/*.npz`, `reports/**/figures/*.png`, and `reports/TB_Detection_PRJ1_Mid-Term_Report_Updated.docx` alongside `/models/`, `/data/`, and `.venv/`.
- Created branch `audit/phase0` from `recover/nov-work` and authored:
  - `docs/artifacts.md`: Complete catalog of all 19 model checkpoint directories (56 files, 11 GB), 7 cached `.npz` prediction files, and 6 dataset directories (`data/`).
  - `docs/audit_report.md`: Empirical reproduction results for both headline figures plus full Step 0.2 checklist (`PASS`/`FAIL`) with `file:line` references, command outputs, layout gap analysis, and prioritized remediation backlog.
  - `docs/handoffs/Code_Auditor.md`: This handoff note.

## Commands to reproduce
```bash
# 1. Inspect recovered Nov 1-23 branch and audit branch
git log --oneline -n 8 audit/phase0

# 2. Run test suite and flake8 lint
.venv/bin/python -m pytest -q
.venv/bin/python -m flake8 src tests

# 3. Check Belarus P* cross-split patient leakage and manifest validation
.venv/bin/python -c "
import csv
from collections import defaultdict
from pathlib import Path
from tb_detection_model.data.validate_processed import validate_dataset
for d in ['data/processed', 'data/processed_multisite', 'data/processed_hospitals/nih', 'data/processed_nih_mont_to_shenzhen']:
    res = validate_dataset(Path(d), report_path=None)
    rows = list(csv.DictReader((Path(d) / 'manifest.csv').open()))
    prefs = defaultdict(set)
    for r in rows:
        stem = Path(r['filename']).stem
        if stem.startswith('P') and 'C' in stem:
            prefs[stem.split('C')[0]].add(r['split'])
    leaks = sum(1 for s in prefs.values() if len(s) > 1)
    print(d, 'validator_leaks=', len(res.patient_leaks), 'belarus_P_cross_split=', leaks)
"
```
(Note: GPU reproduction of `dinov2_518`, `dinov2_multisite_top4`, and `convnext_multisite` was executed via Kubernetes MIG pod `nvidia.com/mig-1g.18gb` using `scripts/launch_eval_k8s.py` pod pattern.)

## Result paths
- `docs/audit_report.md`
- `docs/artifacts.md`
- `docs/handoffs/Code_Auditor.md`
- `recover/nov-work` commits: `f1bd6ff`, `45f79e8`, `6194a31`, `d43f799`, `0eef922`

## Tests run (pytest, ruff, mypy) and outcome
- `pytest -q`: **309 passed in 170.03s** (note: `tests/test_tta.py:269-284` overwrote `reports/metrics_val.json` and `reports/figures/*_val.png` as an unintended side effect; cleaned before committing `recover/nov-work`).
- `flake8 src tests`: **0 findings** (`tox.ini` excludes `src/data/validate_processed.py`).
- `flake8 scripts/*.py streamlit_app.py`: **FAIL** (>60 violations, max McCabe complexity 28 in `scripts/eval_dinov2_large_test.py:79`).
- `ruff`, `black`, `mypy`, `coverage`, `torchxrayvision`: **NOT INSTALLED** in `.venv` or `pyproject.toml`.

## Assumptions made
- `CONTEXT.md` (mtime 2026-11-23) was treated as part of the recovered Nov 1–23 work; `prompt.md`, `docs/task_board.md`, and `docs/decisions.md` (mtime 2026-12-01) were kept untouched as Dec 1 Orchestrator artifacts.
- Belarus TB Portal filenames (`P<patient>C<case>X<xray>.png`) share patient identity across `P<patient>` prefixes (`P10193C1X2` and `P10193C1X3` belong to patient `P10193`).
- `reports/TB_Detection_PRJ1_Mid-Term_Report_Updated.docx` (6.97 MB), `reports/**/*.npz`, and `reports/**/figures/*.png` were excluded from Git via `.gitignore` per Step 0.1 ("Commit only metrics and reports for results").

## Open issues and blockers
- **Reproduction breakage on current HEAD:** Both `dinov2_518` (`70.09%` vs `76.74%`, `-6.65 pp`) and `dinov2_multisite_top4` (`97.86%` vs `98.46%`, `-0.60 pp`) fail the 0.5 pp reproduction bar under current `TBDataset`/`generate_lung_mask` due to unversioned Channel 1 mutations (`train_model.py:257` and `make_dataset.py:498-512`), though both reproduce bit-for-bit under matched Oct 15 / Nov 21 transforms.
- **Belarus patient leakage:** 75 patients leak across splits in `data/processed_multisite`, 72 in `data/processed_hospitals/nih`, and 63 in `data/processed_nih_mont_to_shenzhen`.
- **Test-set threshold/weight tuning:** Active in `predict_model.py:109-148`, `evaluate_hospitals.py:283`, and `scripts/evaluate_*ensemble*.py`.
- **Missing QA tools:** `ruff`, `black`, `mypy`, `coverage`, and `torchxrayvision` must be added to `pyproject.toml` and `uv.lock` before Gate 0 can pass.

## Requests to other agents (links to docs/requests/)
- Refactor Engineer (`T0.2`): Execute prioritized Step 0.3 remediation items P0–P2 listed in `docs/audit_report.md` Section 5 (no separate request file opened as `T0.2` directly consumes `docs/audit_report.md` and this handoff).
