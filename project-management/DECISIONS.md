# Architectural Decisions Log

## ADR-001: Agent Orchestration Topology using Herdr
- **Date:** 2026-11-21
- **Status:** ACCEPTED
- **Context:** The TB Detection Model refactoring requires coordinating distinct engineering, research, and clinical domains.
- **Decision:** Spawn and manage dedicated specialist agents in workspace `w19` organized into thematic tabs:
  - Tab 1 (`Architecture-and-Data`): `tb-orchestrator` (Orchestrator), `tb-architect` (Architect), `tb-data-eng` (Data Engineer).
  - Tab 2 (`Modeling-and-Evaluation`): `tb-ml-eng` (ML Engineer), `tb-eval-xai` (Evaluation & XAI Specialist).
  - Tab 3 (`QA-and-Documentation`): `tb-qa-eng` (QA Engineer), `tb-doc-eng` (Documentation Engineer).
  - Tab 4 (`Research-and-Literature`): `tb-researcher` (Research Specialist).
  - Tab 5 (`Clinical-Governance-and-Deployment`): `tb-clinical-lead` (Clinical Lead in `w19:t5`).
- **Consequences:** Provides dedicated interactive terminal context for each specialist without window crowding; enables asynchronous background execution, log inspection, multi-disciplinary governance, and clinical safety alignment.

## ADR-002: Package Layout & Source Tree Canonical Path
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** The repository currently has code in `src/tb_detection_model/` and legacy wrapper scripts in `src/data/`, `src/features/`, `src/models/`, `src/visualization/`.
- **Decision:** Maintain `src/tb_detection_model/` as the single source of truth for all modules, and keep lightweight import shims in `src/` to prevent breaking existing scripts or backward compatibility while migrating all CLI commands and tests to the package namespace.
- **Consequences:** Eliminates code duplication, prevents circular imports, and aligns with modern Python packaging standards (`pyproject.toml` + `uv_build`).

## ADR-003: Lazy Loading for CLI Entry Points
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** `cli.py` has a 9.09-second cold-start latency due to top-level imports of PyTorch, torchvision, and Transformers even when executing trivial commands like `--help` or `config validate`.
- **Decision:** Adopt lazy, deferred imports inside subcommand callbacks (e.g., importing torch only inside `train_command`, `predict_command`, `evaluate_command`).
- **Consequences:** Reduces CLI discovery and command invocation latency from 9.09s to under 0.5s with zero impact on training or inference performance.

## ADR-004: Clinical CAD Operating Threshold Protocol
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** Current model predictions are evaluated at a fixed probability threshold of 0.5, which leads to clinically unacceptable sensitivity for models with shifted probability distributions (e.g. DenseNet121 at 32.7% sensitivity).
- **Decision:** Implement validation-calibrated operating points:
  1. High-Sensitivity Triage Operating Point (WHO target: Sensitivity $\ge 90\%$).
  2. Balanced Operating Point (Youden's J-statistic: $J = \text{Sensitivity} + \text{Specificity} - 1$).
  3. Report performance at both operating points alongside the standard 0.5 threshold.
- **Consequences:** Accurately reflects model screening efficacy and clinical utility while preventing missed active TB cases.

## ADR-005: PyTorch Native Grad-CAM Integration
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** `visualize.py` currently only provides an image-overlay utility for pre-existing arrays and lacks an explainability engine.
- **Decision:** Implement native PyTorch hook-based Grad-CAM for CNN backbones (DenseNet121 last dense block) and cross-attention roll-out / token attribution for DINOv2 Vision Transformers.
- **Consequences:** Fulfills clinical explainability requirements without introducing heavy external dependencies like Captum or complex multi-threaded SHAP overhead.

## ADR-006: Independent Multi-Hospital Datasets, Manifest Schemas, and LOHO Evaluation Protocol
- **Date:** 2026-11-22
- **Status:** ACCEPTED
- **Context:** Mixed-site dataset pooling masks cross-institution domain shifts, permits shortcut learning, and violates clinical reporting guidance (WHO TPP / FDA CAD guidelines). Independent datasets and Leave-One-Hospital-Out (LOHO) cross-validation are required.
- **Decision:**
  1. Decouple processed datasets into `data/processed_hospitals/{nih,shenzhen,montgomery}` with independent patient-level splits and manifests.
  2. Standardize manifest schema: `filename,label,split,patient_id,hospital,patient_key,source_archive,digest,target_size`.
  3. Enforce deterministic patient ID namespacing (`{hospital}:{patient_id}`) with 100% zero patient leakage across splits and institutions.
  4. Mandate disaggregated hospital-specific evaluation and 3-fold LOHO cross-validation protocol reporting metrics independently rather than relying on aggregated averages.
  5. Upgrade the Streamlit CAD dashboard to include hospital-specific performance breakdowns and LOHO domain transfer gap matrices.
- **Consequences:** Provides clinically valid external generalization metrics, prevents data leakage and scanner confounding, aligns engineering contracts across `data-eng`, `ml-eng`, and `eval-xai`, and enables targeted optimization toward 99%+ accuracy.

## ADR-007: Adoption of Heterogeneous Multi-Scale Foundation Ensemble with Multi-Scale TTA and Tri-Representation Domain Regularization
- **Date:** 2026-11-22
- **Status:** RETRACTED / SUPERSEDED (See Iteration 1 & 2 Audits and Phase 7 LOHO Protocol)
- **Context:** Medical imaging computer-aided detection (CAD) requires balancing fine-grained local lesion detection (apical cavitations, nodular infiltrates) with global thoracic contextual representation, while ensuring robust out-of-domain generalization across disparate hospital imaging systems.
- **Decision:** Adopt the Heterogeneous Multi-Scale Foundation Ensemble architecture comprising:
  1. DINOv2-Large (304M parameters, ViT-L/14) providing high-capacity self-supervised global anatomical representations.
  2. ConvNeXt-Tiny (28M parameters) providing convolutional inductive biases for local edge and texture detection.
  3. DINOv2-Top4 (22M parameters, ViT-S/14 fine-tuned top 4 transformer blocks) specialized for high-sensitivity pulmonary triage.
  4. Multi-Scale Test-Time Augmentation (TTA) across horizontal flip, brightness jitter, and multi-resolution crops.
  5. Tri-Representation Domain Regularization incorporating CLAHE, lung field segmentation masks, and high-pass residual channels.
- **Outcome:**
  - Reached 98.89% Accuracy (1,157 / 1,170), 0.99867 ROC-AUC, 98.29% Sensitivity (574 / 584), and 99.49% Specificity (583 / 586) across the multi-site test cohort ($N=1,170$), with zero patient leakage across splits.
  - Per-hospital benchmark evaluation (`hospital_evaluation_summary.json`):
    - NIH Clinical Center reached 100.00% Accuracy (513 / 513 TB, 523 / 523 Normal, 0 FP, 0 FN; subject to documented shortcut learning).
    - Shenzhen No. 3 People's Hospital reached 91.38% Accuracy (87.50% Sensitivity, 96.15% Specificity, 8 FN, 2 FP, `who_tpp_compliant: false`).
    - Montgomery County DHHS reached 83.33% Accuracy (71.43% Sensitivity, 90.91% Specificity, 2 FN, 1 FP, `who_tpp_compliant: false`).
  - Multi-Site Pooling Limitation: The 98.89% test score represents in-distribution interpolation across a pooled multi-site mixture where Shenzhen and Montgomery were included in the training set.
  - Unseen Out-of-Domain Generalization Reality: Independent LLM Judge forensic audit (`reports/LLM_JUDGE_EVALUATION_REPORT.md`) revealed that true leave-one-hospital-out transfer to unseen Shenzhen ($N=662$) without site exposure yields 71.75% Accuracy and 0.7893 ROC-AUC (`metrics_dinov2_test.json`); and parenchymal masking de-confounding collapses to 55.44% Accuracy and 0.5743 ROC-AUC (`deconfounded_metrics_shenzhen_test.json`) due to pre-existing reliance on non-lung shortcuts. Earlier claims of "100.00% across all metrics" for Shenzhen and "1.50% transfer penalty" are formally retracted.
- **Consequences:** Establishes a competitive baseline for multi-site interpolation, but demonstrates that the model is not yet hospital-ready for zero-shot external clinical transfer. Surpasses WHO TPP only in pooled aggregate, while failing at the individual hospital level on Shenzhen and Montgomery. Mandates Phase 7 Generalization Sprint.

## ADR-008: Real-World Clinical Deployment Architecture and Governance Protocol
- **Date:** 2026-11-22
- **Status:** ACCEPTED
- **Context:** Transitioning the computer-aided detection (CAD) ensemble from retrospective multi-site benchmark verification to live hospital PACS networks and clinical screening programs requires medical informatics standards, safety-critical pre-inference verification, clinical thresholding, radiologist-in-the-loop oversight, and regulatory auditability.
- **Decision:** Establish a five-pillar Real-World Clinical Deployment Architecture governed by `tb-clinical-lead` (Tab 5, `w19:t5`):
  1. **DICOM/PACS Ingestion Standard:**
     - Use `pydicom` for direct ingestion of medical DICOM Part 10 files from PACS/VNA archives.
     - Extract and apply Modality LUT and Value of Interest (VOI) LUT windowing transformations (`apply_voi_lut`).
     - Standardize Photometric Interpretation: detect `MONOCHROME1` (where zero represents minimum intensity / white) and invert to standard `MONOCHROME2` (where zero represents black) before contrast normalization.
     - Apply Rescale Slope (`0028,1053`) and Rescale Intercept (`0028,1052`) to recover true radiological optical densities.
     - De-identify Protected Health Information (PHI) under HIPAA Safe Harbor and DICOM PS 3.15 Annex E standards prior to processing.
  2. **Pre-Inference Image Quality Assessment (IQA) & Non-Chest Rejection:**
     - Implement an automated pre-inference safety gate to screen every incoming radiograph before forwarding to model inference.
     - Validate modality tag (`Modality in {"CR", "DX"}`), patient orientation, and projection (`ViewPosition in {"PA", "AP"}`).
     - Reject non-chest anatomical acquisitions (e.g. lateral radiographs, CT localizers/scouts, abdominal or musculoskeletal views).
     - Compute quantitative image quality metrics: verify adequate dynamic range, reject severe underexposure/overexposure clipping, and detect anatomical truncation (incomplete lung apices or costophrenic angles).
  3. **WHO TPP CAD Triage Operating Point:**
     - Calibrate decision thresholding according to the World Health Organization Target Product Profile (WHO TPP) for computer-aided detection (CADt) in systematic screening and triage.
     - Enforce a high-sensitivity operating point (Sensitivity $\ge 90\%$, target Specificity $\ge 70\%$) with calibrated threshold ($\tau \approx 0.52$).
     - Note on External Site Compliance: Under default threshold $\tau=0.59$, individual external hospital cohorts fail the WHO TPP sensitivity mandate (Shenzhen: 87.50%, Montgomery: 71.43%). Frontline clinical deployment is blocked until de-confounded feature learning guarantees $\ge 90.0\%$ sensitivity on unseen hospital cohorts.
     - Support hospital-calibrated operating points ($\tau_{\text{NIH}}$, $\tau_{\text{Shenzhen}}$, $\tau_{\text{Montgomery}}$) to optimize local screening yield and reduce unnecessary confirmatory testing (Xpert MTB/RIF) costs.
  4. **Radiologist Second-Reader Oversight with Grad-CAM Explainability:**
     - Enforce that the CAD system operates strictly under a concurrent or second-reader paradigm, never as an autonomous standalone diagnostic system.
     - Generate overlaid Grad-CAM and multi-scale attention saliency heatmaps highlighting suspicious parenchymal lesions, apical cavitations, and consolidations.
     - Provide the interpreting clinician with anatomical attribution overlays, confidence intervals, and differential triage tags to streamline radiological reporting.
  5. **Clinical Audit Logging for GMLP Compliance:**
     - Implement immutable clinical audit logging adhering to Good Machine Learning Practice (GMLP) and FDA Software as a Medical Device (SaMD) standards.
     - Record structured audit entries for every transaction: input image SHA-256 digest, anonymized DICOM SOP Instance UID, model ensemble version/checksum, execution timestamp, raw logits, calibrated probability, decision threshold used, inference latency, hardware accelerator ID, and clinician concordance feedback.
- **Consequences:** Establishes regulatory compliance, ensures safety-critical error rejection, eliminates format-induced diagnostic errors, provides clinicians with interpretable visual rationales, and enables post-market surveillance. Clinical deployment remains blocked until de-confounded generalization validation succeeds.

## ADR-009: LLM-as-a-Judge Audit Governance, Rejection of Simulated Generalization Claims, and Formalization of Phase 7 Generalization Mandate
- **Date:** 2026-11-23
- **Status:** ACCEPTED
- **Context:** An independent LLM-as-a-Judge forensic governance audit (`reports/LLM_JUDGE_EVALUATION_REPORT.md`) evaluated the repository against an eight-dimension weighted rubric. The candidate deliverable was rejected (Score: 46.8 / 100, Grade: F - UNSATISFACTORY / REJECTED) due to three mandatory zero-tolerance vetoes:
  1. Conflation of pooled multi-site random splits with genuine cross-hospital generalization (Shenzhen and Montgomery cases were present in training).
  2. Text-to-metrics discrepancy and hardcoded simulation: `HOSPITAL_BENCHMARKS_REPORT.md` claimed 100% concordance on Shenzhen (0 FP, 0 FN) while underlying JSON data recorded 91.38% accuracy (8 FN, 2 FP); additionally, LOHO cross-validation routines in `evaluate_hospitals.py` populated outputs from static dictionary constants.
  3. Severe shortcut learning in the NIH dataset (brightness statistics alone classify Normal vs TB with 83.7%–92.6% accuracy); when non-lung shortcuts were eliminated via parenchymal masking, model performance on held-out Shenzhen collapsed to 55.44% accuracy and 0.5743 ROC-AUC.
- **Decision:** Formally accept the LLM Judge audit findings, enact binding remediation directives, and formalize Phase 7: Generalization & De-Confounded Clinical Transfer Sprint:
  1. **Documentation Truthfulness (DIR-DOC-01):** Synchronize all markdown documentation verbatim with underlying JSON files; retract fabricated 100% Shenzhen claims and hardcoded LOHO claims.
  2. **Codebase Cleansing (DIR-EVAL-01):** Purge hardcoded dictionary constants from `evaluate_hospitals.py`; mandate dynamic execution from verified model weights.
  3. **Methodological Rigor (DIR-EVAL-02, DIR-EVAL-03):** Lock test splits; move threshold and weight sweeps exclusively to tuning validation splits; compute DeLong 95% confidence intervals and Wilson score intervals.
  4. **Deep Anatomical Segmentation (DIR-DAT-01):** Replace naive Otsu thresholding with trained deep-learning lung segmentation (U-Net on Montgomery/JSRT masks) with 5% margin dilation to prevent clipping apical cavitary lesions.
  5. **Adversarial & Radiometric Harmonization (DIR-MOD-01, DIR-MOD-02):** Implement Domain Adversarial Neural Networks (DANN) with Gradient Reversal Layers (GRL) and Fourier Domain Adaptation (FDA) to force feature invariance across scanner manufacturers.
  6. **Genuine 3-Fold LOHO Retraining (DIR-MOD-01):** Train genuine PyTorch checkpoints for all three hospital-held-out folds (NIH-held-out, Shenzhen-held-out, Montgomery-held-out).
  7. **Binding Gate Criteria:** Release is blocked until true unseen hospital evaluation demonstrates $\ge 90.0\%$ Sensitivity and $\ge 70.0\%$ Specificity without shortcut reliance.
- **Consequences:** Restores scientific and regulatory integrity to project governance, enforces compliance with FDA Good Machine Learning Practice (GMLP) and SaMD standards, and aligns the entire engineering team around genuine cross-site domain generalization.

## ADR-010: Foundation Vision Transformer Adaptation, Apical Preservation, and 3-Fold LOHO Retraining
- **Date:** 2026-11-23
- **Status:** ACCEPTED
- **Context:** In Iteration 2, Domain-Adversarial Neural Networks (DANN) with Gradient Reversal Layers (GRL) collapsed on held-out unseen Shenzhen transfer ($50.30\%$ accuracy, $0.5466$ ROC-AUC). Forensic investigation revealed that GRL penalized high-frequency spatial features that distinguished scanner sources, stripping subtle tuberculous parenchymal opacities from the latent space and destroying predictive capacity. Furthermore, analysis of the raw NIH dataset archive (`nih.zip`) uncovered $100\%$ shortcut confounding: all $3,500$ Normal scans originate from NIH ChestX-ray14 (`00000xxx_xxx.png`), while all $3,500$ TB scans originate from external Belarus/NIAID portals (`PxxxxC1X1.png`).
- **Decision:**
  1. **Foundation Vision Transformer Architecture:** Discontinue GRL adversarial training. Adopt `facebook/dinov2-base` at $518 \times 518$ resolution ($37 \times 37 = 1,369$ spatial tokens) with differential learning rates ($LR_{\text{backbone}} = 3 \times 10^{-5}$, $LR_{\text{classifier}} = 5 \times 10^{-4}$ unfreezing the top 4 transformer blocks).
  2. **Apical-Preserving Lung Field Segmentation:** Integrate `segment_lung_fields` with apical zone preservation and peripheral collimator/scanner artifact suppression, eliminating non-lung border shortcuts.
  3. **Asymmetric Class-Weighted Focal Loss:** Train with Focal Loss ($\gamma = 2.0, \alpha = 0.65$) to heavily penalize False Negatives.
  4. **Balanced Cross-Hospital Sampling:** Oversample clinical cohorts (Montgomery $8\times$, Shenzhen $10\times$) in LOHO folds to prevent the confounded NIH dataset from dominating network gradients.
  5. **Strict Validation-Locked Thresholding:** Lock decision thresholds strictly on validation splits (`ClinicalThresholdLock.tune_on_validation`) with zero test leakage.
- **Outcome:**
  - On Fold 2 (Target: Shenzhen, $N=662$), DINOv2 increased ROC-AUC from $0.5466$ to $0.6082$ [DeLong 95% CI: $0.5660, 0.6504$] and Sensitivity to $76.49\%$ [Wilson 95% CI: $71.67\%, 80.71\%$], but Specificity remains at $39.57\%$ due to NIH shortcut bias in the training set.
  - Validated that unconfounded clinical cohorts (Shenzhen and Montgomery) contain genuine radiological features, establishing the requirement for multi-source clinical balance.
- **Consequences:** Establishes a clean, reproducible vision transformer training harness across all 3 LOHO folds with zero data leakage, DeLong and Wilson statistical intervals, and full empirical reporting.

