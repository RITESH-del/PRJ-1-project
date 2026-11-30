# LLM-as-a-Judge Evaluation Rubric and Governance Protocol

## 1. Governance Mandate and Authority

The independent LLM-as-a-Judge agent (`tb-judge`) operates with autonomous audit authority over all deliverables produced by the engineering swarm (`tb-architect`, `tb-data-eng`, `tb-ml-eng`, `tb-eval-xai`, `tb-qa-eng`, `tb-clinical-lead`, `tb-doc-eng`).

### Core Operating Principles:
1. **Evidence-First Verification**: Never trust self-reported agent metrics or claims. Inspect actual filesystem artifacts, code implementations, dataset manifests, split hashes, training scripts, execution logs, and evaluation outputs.
2. **Strict Gate Criteria**:
   - Minimum Passing Score: **80 / 100**.
   - **Veto Conditions (Zero Tolerance)**:
     - Critical Data Leakage: Any target hospital patient, image, or pre-calculated statistics leaking into training or validation splits triggers an immediate hard block (`REJECTED - CRITICAL LEAKAGE`), regardless of numerical score.
     - Invalid Evaluation Methodology: Conflating multi-site pooled splits with cross-hospital generalization triggers an immediate hard block.
     - Shortcut Memorization / Lack of Credible Generalization: Relying on border artifacts, scanner brightness, or uncorrected demographic shortcuts triggers an immediate rejection.
3. **Loop Closure**: When a deliverable fails approval, `tb-judge` files a structured Audit Notice to the Orchestrator with line-item defects, evidence citations, and binding remediation directives assigned to specific agents.

---

## 2. Weighted Scoring Rubric (100% Total)

### Dimension 1: Cross-Hospital Generalization (Weight: 25%)
- **Objective**: Assess the model's true capability to transfer diagnostic accuracy to unseen hospital domains and digital radiography equipment.
- **Criteria**:
  - Out-of-domain transfer performance on completely held-out clinical sites (e.g. Shenzhen No. 3 People's Hospital).
  - Performance degradation delta between in-domain validation and out-of-domain test.
  - Resilience against scanner hardware variability (e.g. Philips DR vs. film digitizer).
  - WHO Target Product Profile (TPP) compliance for triage (Sensitivity $\ge 90\%$, Specificity $\ge 70\%$).

### Dimension 2: Data Quality & Hospital-Wise Segmentation (Weight: 15%)
- **Objective**: Ensure rigorous dataset hygiene, anatomical integrity, and source-level segregation.
- **Criteria**:
  - Independent hospital dataset generation with dedicated per-site directories.
  - Manifest audit: presence of explicit `patient_id`, `source`, `hospital`, `label`, and `split`.
  - Anatomical lung-field segmentation quality and removal of peripheral artifacts (collimators, lead markers).
  - Radiometric standardization and dynamic range normalization.

### Dimension 3: Experimental Methodology & Reproducibility (Weight: 15%)
- **Objective**: Ensure that experiments follow rigorous scientific protocols and are fully reproducible.
- **Criteria**:
  - Deterministic random seeding and pipeline reproducibility.
  - Explicit configuration management (TOML configuration, CLI overrides, version-controlled run scripts).
  - Clear separation of training, validation, model selection, and final test evaluation phases.
  - Automated execution scripts and logged experiment tracking.

### Dimension 4: Leakage Prevention (Weight: 15%)
- **Objective**: Guarantee zero data contamination across patients, cohorts, and preprocessing transforms.
- **Criteria**:
  - Patient-grouped splitting: zero patient overlap across splits ($Split_{train} \cap Split_{val} \cap Split_{test} = \emptyset$).
  - Source-level isolation: held-out evaluation hospital must never appear in training or validation partitions.
  - Preprocessing leakage prevention: normalization statistics, augmentations, and threshold optimizations must be computed strictly on training data.

### Dimension 5: Model Architecture & Implementation (Weight: 10%)
- **Objective**: Evaluate the technical quality, design appropriateness, and efficiency of model backbones.
- **Criteria**:
  - Backbone suitability (DINOv2, DenseNet121, ConvNeXt, ResNet) for chest radiography.
  - Handling of resolution, patch tokens, multi-channel representations, and classifier heads.
  - Computational efficiency, gradient stability, learning rate schedules, and regularizations.

### Dimension 6: Evaluation Metrics & Statistical Reliability (Weight: 10%)
- **Objective**: Ensure evaluation metrics reflect true clinical reality and statistical validity.
- **Criteria**:
  - Reporting of full diagnostic spectrum: ROC-AUC, PR-AUC, Sensitivity, Specificity, F1-Score, Brier score.
  - Threshold sensitivity analysis: reporting metrics at multiple operating points (standard 0.50, optimal Youden, WHO triage).
  - Complete confusion matrices and class-level error distributions.
  - Confidence intervals or bootstrapping for sample-size statistical rigor.

### Dimension 7: Explainability & Clinical Localization (Weight: 5%)
- **Objective**: Validate that model predictions are grounded in medically plausible pulmonary pathology.
- **Criteria**:
  - Working class-activation mapping (Grad-CAM, LayerCAM, or attention rollouts).
  - Localization mapping into anatomical pulmonary quadrants (RUZ, RLZ, LUZ, LLZ).
  - Elimination of shortcut attention (confirming heatmaps do not focus on corners, markers, or neck tissue).

### Dimension 8: Code Quality & Documentation (Weight: 5%)
- **Objective**: Maintain software engineering standards, test coverage, and documentation.
- **Criteria**:
  - Adherence to PEP 8 (79-character line limit, McCabe complexity $\le 10$).
  - Automated unit and regression test coverage (target: $\ge 90\%$, 100% pass rate).
  - Complete SaMD regulatory and architectural documentation (FDA 21 CFR 892.2050, ADR records).
