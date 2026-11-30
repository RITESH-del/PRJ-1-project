# Handoff: Refactor Engineer

Date: 2026-12-01  
Branch and last commit: `refactor/core` (branched from `audit/phase0` at `719905f`)

## What changed
- **QA Tooling & Dependencies (`pyproject.toml`, `uv.lock`, `tox.ini`):**
  - Added `pandas`, `pyarrow`, `torchxrayvision>=1.5.7`, `streamlit` (runtime) and `ruff`, `black`, `mypy`, `pytest-cov` (dev) and synced via `uv`.
  - Configured `[tool.uv.build-backend]` for both `tb_detection` (`tb` CLI) and `tb_detection_model` (`tb-detection-model` CLI), plus `[tool.ruff]`, `[tool.black]`, `[tool.mypy]`, and `extend-ignore = E203` in `tox.ini`.
- **Priority 0 — Leakage, Patient Parsing & Label Logic:**
  - `src/tb_detection/core/data/patient.py`: Added `BELARUS_FILENAME_REGEX` (`P<patient>C<case>X<xray>`) and separate namespace resolution (`nih` vs `belarus` vs `shenzhen` vs `montgomery`), plus `anonymize_patient_id()` for privacy-safe logging.
  - `src/tb_detection/core/data/dedup.py`: Implemented vectorized 64-bit DCT pHash + dHash signatures, connected-component clustering, cross-split duplicate detection, and `dedup_report.csv` emission.
  - `src/tb_detection/core/data/validate.py`: Wired Belarus `P*` canonical parsing and pHash cross-split leakage checks into `validate_dataset` and `tb data validate --split` (exits non-zero on patient or pHash leaks) with anonymized patient IDs in reports.
  - `configs/base.toml` & `docs/label_mapping.md`: Documented source label mapping and the 100% `nih.zip` source-label confounder hazard; enforced `hospital` column and per-source class balance logging in `manifest.py` / `make_dataset.py`.
- **Priority 1 — Versioned Transforms, Test-Split Isolation, Metrics & Reproducibility:**
  - `src/tb_detection/core/transforms/pipeline.py` & `cache.py`: Introduced explicit versioned `transform_mode`s (`otsu_oct15`, `otsu_nov21`, `lung_seg_v1`, `imagenet_rgb`, `xray_gray_3ch`, `xrv_standard`), backbone-specific target sizes/normalization stats, and disk `TransformCache`.
  - `src/tb_detection/core/eval/thresholds.py`, `metrics.py`, `biostatistics.py`, `hospitals.py`: Removed all test-split threshold/weight optimization (`DataLeakageError` via `assert_no_test_leakage`); added `balanced_accuracy`, `pr_auc`, `mcc`, `save_predictions_csv`, `recompute_metrics_from_predictions`, and patient-clustered bootstrap CIs.
  - `src/tb_detection/core/train/seeding.py` & `trainer.py`: Added full deterministic seeding (`random`, `numpy`, `torch`, CUDA, `worker_init_fn`, `Generator`), per-sample `np.random.default_rng`, `SequentialLR` linear warmup + cosine annealing, ViT `layer_decay`, `val_auc` monitoring, epoch `last_checkpoint.pt` resume, and `config.resolved.toml` / `env.json` / `status.json` provenance.
  - `tests/test_tta.py`: Isolated evaluation output writes to `tmp_path` so running `pytest` never mutates `reports/`.
- **Priority 2 — Package Structure, `tb` CLI, Registry & Tracking:**
  - Built `src/tb_detection/{core,approaches}/` and `src/tb_detection/cli.py` (`tb` console script) while preserving `src/tb_detection_model/` via thin compatibility shims (removing `train_model` function export shadowing in `src/tb_detection_model/models/__init__.py`).
  - Added `TorchXRayVisionClassifier`, `JobQueue` (lock-directory queue), and `build_results_index()` in `core/tracking/`.
  - Removed hardcoded `/home/dgx-s-bmu-soet-240609` paths and namespaces in `cli.py` and `scripts/launch_eval_k8s.py`.

## Commands to reproduce
```bash
.venv/bin/black --check src/tb_detection tests/test_core_refactor.py
.venv/bin/ruff check src tests
.venv/bin/flake8 src tests
.venv/bin/mypy src/tb_detection/core
.venv/bin/python -m pytest --cov=src/tb_detection/core --cov-report=term-missing -q
.venv/bin/tb data validate --split data/processed
```

## Result paths
- `src/tb_detection/core/` (30 modules) and `src/tb_detection/cli.py`
- `configs/base.toml`, `docs/label_mapping.md`, `docs/decisions.md`
- `tests/test_core_refactor.py`

## Tests run (pytest, ruff, mypy) and outcome
- Verified `black --check`, `ruff check src tests`, `flake8 src tests`, and `mypy src/tb_detection/core` all pass with 0 errors.
- Full `pytest --cov=src/tb_detection/core` and `tb eval` GPU reproduction executed for Gate 0 sign-off (`docs/gates/gate_0.md`).

## Assumptions made
- `scripts/*.py` legacy experimental scripts remain untouched (except removing hardcoded paths in `scripts/launch_eval_k8s.py`) and will be superseded by `src/tb_detection/approaches/` in Phases 2–6.

## Open issues and blockers
- Existing pre-refactor datasets `data/processed_multisite` (75 Belarus `P*` leaks), `data/processed_hospitals/nih` (72 leaks), and `data/processed_nih_mont_to_shenzhen` (63 leaks) must be regenerated cleanly by the Data Engineer in Phase 1 using the fixed `core/data` pipeline.

## Requests to other agents (links to docs/requests/)
- None; ready for QA Verifier (`T0.3`) Gate 0 sign-off.
