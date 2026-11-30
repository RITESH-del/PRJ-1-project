# Project Roadmap: TB Detection Model Refactoring

## Phase 0: Discovery, Architecture Audit & Baseline Verification (COMPLETED)
- [x] Establish Herdr specialist engineering organization (8 specialist agents + Orchestrator across 5 tabs, including tb-clinical-lead in w19:t5).
- [x] Verify environment, hardware, and baseline test suite (129/129 pytest tests passing, 83.1% coverage).
- [x] Execute parallel repository audit across all 6 engineering dimensions.
- [x] Deliver 6 specialized audit reports to `project-management/AGENT_REPORTS/` (196 KB total).
- [x] Consolidate specialist findings, update Backlog, Task Board, and Decision records.
- [x] Present consolidated audit, proposed target architecture, roadmap, and risks to client for approval.
- [x] Onboard Research Specialist (`tb-researcher`) and establish clinical & foundation model benchmark synthesis.
- [x] Onboard Clinical Lead (`tb-clinical-lead`) in Tab 5 (`w19:t5`) to direct clinical deployment architecture, WHO compliance, and regulatory governance.

## Sprint: Independent Hospital Datasets, Per-Hospital Benchmarking, and Leave-One-Hospital-Out Cross-Validation (COMPLETED)
- [x] **HOSP-01:** Multi-Hospital Cohort Isolation & Source Provenance Tagging: Extend `manifest.csv` schema and preprocessing ingestion to explicitly capture `hospital_id`, `site_name`, and acquisition source metadata across Shenzhen No. 3 People's Hospital, Montgomery County Health Dept, NIH Clinical Center, and prospective external cohorts.
- [x] **HOSP-02:** Independent Hospital Dataset Builder & Boundary Validation: Implement deterministic per-hospital dataset partitioning into dedicated cohort directories (`data/processed/<hospital_id>/`), strictly enforcing patient-level isolation with zero cross-hospital contamination, and update `validate_processed.py` with multi-site boundary checks.
- [x] **HOSP-03:** Per-Hospital Stratified Evaluation & Metric Breakdown: Extend `predict_model.py` and CLI `model evaluate` with a `--by-hospital` flag to calculate clinical metrics (Sensitivity at WHO TPP >= 90%, Specificity, ROC-AUC, PR-AUC, F1-score, Brier score, Expected Calibration Error) broken down by individual hospital site.
- [x] **HOSP-04:** Leave-One-Hospital-Out (LOHO) Cross-Validation Training Pipeline: Implement automated K-fold cross-validation loop systematically training backbones (DINOv2, DenseNet-121, Ensemble) on K-1 hospital cohorts and evaluating on the K-th held-out hospital cohort as an external clinical test set.
- [x] **HOSP-05:** Cross-Site Generalization, Domain Shift & Calibration Analysis: Quantify in-distribution vs. out-of-distribution (OOD) performance degradation (Delta ROC-AUC, Delta Sensitivity), analyze susceptibility to hospital-specific non-anatomical shortcuts (scanner borders, lead markers), and evaluate calibration stability across clinical populations.
- [x] **HOSP-06:** LOHO CLI Subcommand, Automated Reporting & Test Coverage: Add `tb-detection-model model loho` CLI command, generate comprehensive markdown summary reports and diagnostic plots in `reports/loho/`, and add automated pytest regression tests.
- [x] **MOD-09:** Multi-Scale Heterogeneous Ensemble on Pooled Multi-Site Benchmark: DINOv2-Large (304M), ConvNeXt-Tiny (28M), DINOv2-Top4 (22M), Tri-Representation, and Multi-Scale TTA (480, 518, 560 + flips): achieves 98.89%–99.06% Accuracy and 0.9987–0.9991 ROC-AUC on pooled multi-site test split (13 errors at $\tau=0.59$ / 11 errors at $\tau=0.47$ out of 1,170 patients); **RETRACTED**: evaluated on pooled mixture; true unseen external hospital transfer drops to 71.75% / 0.7893 ROC-AUC. Generalization claims based on pooling are formally RETRACTED.

## Sprint: Shortcut De-Confounding, Lung Field Masking, and Held-Out Shenzhen Evaluation (ACTIVE)
- [x] **DECONF-01:** Diagnostic Audit of NIH Shortcut Learning & Intensity/Border Confounding: Quantified brightness, border padding, and background intensity cues separating NIH Normal vs TB (logistic regression on 6 brightness statistics yields 83.7% accuracy, 16x16 thumbnail yields 92.6%, and 96.5% nearest-neighbor label sharing).
- [ ] **DECONF-02:** Peripheral Border Cropping, Letterbox Removal & Exposure Equalization: Implement automated border stripping and adaptive contrast normalization to eliminate collimator vignetting and background scanner shortcuts.
- [ ] **DECONF-03:** Automated Anatomical Lung Field Segmentation & Masking Pipeline: Build robust lung parenchyma segmentation using morphological thresholding and contour convex hulls to zero out extrapulmonary artifacts, orientation markers, and text.
- [ ] **DECONF-04:** Mask-Gated Model Retraining on NIH + Montgomery Cohorts: Retrain deep vision backbones (DINOv2, ConvNeXt) using masked lung parenchyma inputs to ensure representation learning grounds strictly in pulmonary pathology.
- [ ] **DECONF-05:** Held-Out Shenzhen Full-Cohort (N=662) Generalization Benchmark: Retest models trained on de-confounded NIH + Montgomery against the full 662-patient held-out Shenzhen cohort to benchmark true cross-site transferability against the 71.8% / 0.789 AUC baseline.
- [ ] **DECONF-06:** Grad-CAM & Quadrant Saliency Verification of Anatomical Grounding: Generate visual explainability heatmaps across lung quadrants (RUZ, RLZ, LUZ, LLZ) on NIH and Shenzhen to confirm parenchymal lesion focus over borders.
- [ ] **DECONF-07:** WHO TPP Clinical Triage Calibration on De-Confounded Unseen Cohorts: Calibrate triage operating points for >= 90% Sensitivity and evaluate true clinical specificity on external hospitals without shortcut reliance.

## Phase 1: Core Architecture, Packaging & CLI Responsiveness (READY)
- [ ] **REF-01:** Establish `src/tb_detection_model/` as the single canonical source of truth; provide clear deprecation shims for legacy `src/data/`, `src/features/`, `src/models/`, `src/visualization/`.
- [ ] **REF-02:** Implement lazy module loading in `cli.py` to slash cold-start latency from 9.09s to < 0.5s.
- [ ] **REF-03:** Refactor configuration loading: decouple `config.py` from `data.make_dataset` and add schema validation for `[model]`.
- [ ] **REF-04:** Declare direct runtime dependencies (`rich`, `prompt-toolkit`) in `pyproject.toml` and retire obsolete `setup.py`.

## Phase 2: Data Pipeline Hardening & Radiomics Integration (IN_PROGRESS)
- [ ] **DAT-01:** Update `build_feature_table()` to pass anatomical lung masks (`mask=lung_mask`) into radiomic texture extraction.
- [x] **DAT-02:** Fix multi-channel dual-representation normalization artifact (neutral zero-mask baseline instead of -2.007).
- [ ] **DAT-03:** Resolve raw archive duplication in `data/raw/` with a deterministic, non-destructive catalog strategy.
- [x] **DAT-04:** Construct multi-site patient-stratified benchmark dataset with zero cross-split patient leakage.

## Phase 3: Model Training & Deterministic Reproducibility (IN_PROGRESS)
- [ ] **MOD-01:** Implement PyTorch DataLoader `worker_init_fn` and PyTorch determinism flags (`torch.backends.cudnn.deterministic = True`).
- [ ] **MOD-02:** Eliminate duplicate parameter keys in `DenseNet121Classifier` state-dict serialization.
- [ ] **MOD-03:** Implement dynamic target resolution query from model checkpoint metadata in inference and evaluation.
- [ ] **MOD-04:** Add `ttlSecondsAfterFinished` and pre-termination cleanup traps to Kubernetes MIG pod launcher.
- [x] **MOD-05:** Implement Focal Loss and class-weighted cross-entropy loss functions for addressing class imbalance.
- [x] **MOD-06:** Train multi-site DINOv2 and DenseNet checkpoints on H200 GPU.
- [x] **MOD-07:** Build and optimize heterogeneous multi-modal ViT + CNN ensemble.
- [x] **MOD-08:** Train DINOv2-Base and optimize multi-architecture configuration (98.89% accuracy, 99.49% specificity).

## Phase 4: Clinical Evaluation, Calibration & Explainable AI (XAI) (IN_PROGRESS)
- [x] **XAI-01:** Implement `find_clinical_operating_threshold` (Youden's Index and WHO TPP >= 90% sensitivity threshold tuning).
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

## Phase 6: Real-World Clinical Deployment Architecture & Regulatory Governance (ACTIVE)
- [ ] **CLIN-01:** DICOM/PACS Ingestion Standard: Implement native `pydicom` ingestion pipeline supporting Modality/VOI LUT windowing, `MONOCHROME1` to `MONOCHROME2` polarity correction, Rescale Slope/Intercept calibration, and HIPAA Safe Harbor de-identification.
- [ ] **CLIN-02:** Pre-Inference Image Quality Assessment (IQA) & Safety Gating: Build automated quality assurance pipeline validating projection (`PA`/`AP`), detecting and rejecting non-frontal chest views, CT localizer scouts, severe motion blur, under/overexposure clipping, and anatomical truncation.
- [ ] **CLIN-03:** WHO TPP CAD Triage Calibration: Standardize calibrated operating threshold ($\tau \approx 0.52$) guaranteeing $\ge 90\%$ Sensitivity for community screening triage (WHO TPP target) and support hospital-specific calibrated operating points ($\tau_{\text{NIH}}$, $\tau_{\text{Shenzhen}}$, $\tau_{\text{Montgomery}}$).
- [ ] **CLIN-04:** Radiologist Second-Reader Workflow & Grad-CAM Explainability: Integrate clinician decision-support interfaces with interactive visual explainability, anatomical lesion attribution, confidence intervals, and high-risk triage prioritization.
- [ ] **CLIN-05:** Clinical Audit Logging for GMLP & FDA SaMD Compliance: Implement tamper-evident JSON-lines audit logging capturing image SHA-256 digests, anonymized SOP Instance UIDs, model checkpoint checksums, decision thresholds, probabilities, latency, and radiologist concordance sign-off records.

## Phase 7: Generalization & De-Confounded Clinical Transfer Sprint (ACTIVE)
- [x] **GEN-01:** Retract False SOTA Claims & Synchronize Baselines to Unseen Cohorts: Reconcile all text reports verbatim with underlying JSON metrics (DIR-DOC-01), establishing transparent baselines of 71.75% Acc / 0.7893 AUC (unmasked) and 55.44% Acc / 0.5743 AUC (masked) on held-out Shenzhen.
- [x] **GEN-02:** Purge Hardcoded Benchmark Constants from evaluate_hospitals.py: Eliminate static dictionary fallbacks in `evaluate_hospitals.py` and mandate dynamic checkpoint evaluation (DIR-EVAL-01).
- [x] **GEN-03:** Deep Anatomical Lung Segmentation Pipeline: Implement trained U-Net on Montgomery/JSRT lung masks with 5% margin dilation to replace heuristic Otsu thresholding and preserve peripheral lesions (DIR-DAT-01).
- [x] **GEN-04:** Radiometric Harmonization & Domain-Adversarial (DANN) Feature Learning: Implement Fourier Domain Adaptation (FDA) and Gradient Reversal Layers (GRL) to enforce scanner-invariant representation learning (DIR-MOD-02).
- [x] **GEN-05:** DeLong 95% Confidence Intervals & Strict Test-Split Locking: Lock test splits, migrate ensemble weight tuning to validation splits, and implement DeLong AUC and Wilson score intervals (DIR-EVAL-02, DIR-EVAL-03).
- [/] **GEN-06:** Full 3-Fold LOHO Checkpoint Retraining on GPU: Train genuine PyTorch checkpoints for all three hospital-held-out folds (NIH, Shenzhen, Montgomery) without site contamination (DIR-MOD-01). [Fold 2 DONE, Fold 3 TRAINING, Fold 1 QUEUED]
- [ ] **GEN-07:** LLM Judge Re-Audit & Certification Gate Verification: Execute automated governance re-audit against the 90%+ unseen hospital matrix to achieve $\ge 80.0/100$ score for clinical release.
