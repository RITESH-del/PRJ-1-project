# Project Roadmap: TB Detection Model Refactoring

## Phase 0: Discovery, Architecture Audit & Baseline Verification (COMPLETED)
- [x] Establish Herdr specialist engineering organization (6 specialist agents + Orchestrator).
- [x] Verify environment, hardware, and baseline test suite (129/129 pytest tests passing, 83.1% coverage).
- [x] Execute parallel repository audit across all 6 engineering dimensions.
- [x] Deliver 6 specialized audit reports to `project-management/AGENT_REPORTS/` (196 KB total).
- [x] Consolidate specialist findings, update Backlog, Task Board, and Decision records.
- [x] Present consolidated audit, proposed target architecture, roadmap, and risks to client for approval.

## Phase 1: Core Architecture, Packaging & CLI Responsiveness (READY)
- [ ] **REF-01:** Establish `src/tb_detection_model/` as the single canonical source of truth; provide clear deprecation shims for legacy `src/data/`, `src/features/`, `src/models/`, `src/visualization/`.
- [ ] **REF-02:** Implement lazy module loading in `cli.py` to slash cold-start latency from **9.09s to < 0.5s**.
- [ ] **REF-03:** Refactor configuration loading: decouple `config.py` from `data.make_dataset` and add schema validation for `[model]`.
- [ ] **REF-04:** Declare direct runtime dependencies (`rich`, `prompt-toolkit`) in `pyproject.toml` and retire obsolete `setup.py`.

## Phase 2: Data Pipeline Hardening & Radiomics Integration (READY)
- [ ] **DAT-01:** Update `build_feature_table()` to pass anatomical lung masks (`mask=lung_mask`) into radiomic texture extraction.
- [ ] **DAT-02:** Fix multi-channel dual-representation normalization artifact (neutral zero-mask baseline instead of $-2.007$).
- [ ] **DAT-03:** Resolve raw archive duplication in `data/raw/` with a deterministic, non-destructive catalog strategy.

## Phase 3: Model Training & Deterministic Reproducibility (READY)
- [ ] **MOD-01:** Implement PyTorch DataLoader `worker_init_fn` and PyTorch determinism flags (`torch.backends.cudnn.deterministic = True`).
- [ ] **MOD-02:** Eliminate duplicate parameter keys in `DenseNet121Classifier` state-dict serialization.
- [ ] **MOD-03:** Implement dynamic target resolution query from model checkpoint metadata in inference and evaluation.
- [ ] **MOD-04:** Add `ttlSecondsAfterFinished` and pre-termination cleanup traps to Kubernetes MIG pod launcher.

## Phase 4: Clinical Evaluation, Calibration & Explainable AI (XAI) (READY)
- [ ] **XAI-01:** Implement `find_clinical_operating_threshold` (Youden's Index and WHO TPP $\ge 90\%$ sensitivity threshold tuning).
- [ ] **XAI-02:** Implement native PyTorch Grad-CAM and attention saliency map extraction in `visualize.py` and `predict_model.py`.
- [ ] **XAI-03:** Add Precision-Recall curves (PR-AUC), Expected Calibration Error (ECE), and 95% bootstrap confidence intervals.
- [ ] **XAI-04:** Add explicit CAD research disclaimers, confidence bounds, and regulatory boundary warnings to all CLI outputs.

## Phase 5: QA Hardening, Test Suite Optimization & Documentation Sync (READY)
- [ ] **QA-01:** Mark slow neural network tests with `@pytest.mark.slow` for rapid sub-second unit test feedback.
- [ ] **QA-02:** Add end-to-end integration tests for `model evaluate` and `config show`.
- [ ] **QA-03:** Update `test_environment.py` to enforce `Python >= 3.12`.
- [ ] **DOC-01:** Rewrite `README.md` to reflect the production deep learning and radiomics CLI.
- [ ] **DOC-02:** Synchronize `AGENTS.md` and `CONTRIBUTING.md` to remove legacy placeholder contradictions.
- [ ] **DOC-03:** Fix or modernize Sphinx documentation scaffold in `docs/`.
