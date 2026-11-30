# Project Context, Generalization Mandate, and Operating Principles

## 1. Project Overview & Primary Clinical Objective

**TB Detection Model** is an investigational medical artificial intelligence system designed for automated computer-aided detection (CAD) and triage of pulmonary tuberculosis from digital chest radiographs (CXRs).

The ultimate clinical objective is deployment in real-world healthcare settings—ranging from high-throughput outpatient clinics to resource-constrained primary screening centers—as a reliable second reader and automated triage tool adhering to **World Health Organization (WHO) Target Product Profiles (TPP)** and **FDA 21 CFR 892.2050 (Class II SaMD)** standards.

---

## 2. Cross-Hospital Generalization Mandate

Real-world clinical utility depends fundamentally on out-of-domain robustness. A CAD model deployed across different healthcare networks encounters substantial distribution shifts driven by variations in X-ray equipment (direct digital radiography vs. computed radiography vs. digitized film), sensor gain, detector resolution, exposure settings, patient demographics, and disease severity.

### Key Evaluation Benchmark Targets
To be considered clinically viable and approved for real-world deployment, the system must achieve:
- **$\ge 90.0\%$ on ALL key diagnostic metrics on unseen external hospital cohorts**:
  - **Sensitivity (Recall)**: $\ge 90.0\%$ (WHO TPP triage requirement: minimize missed active tuberculosis cases)
  - **Specificity**: $\ge 90.0\%$ (clinical operational target; WHO triage minimum $\ge 70.0\%$ to avoid overwhelming confirmatory GeneXpert testing)
  - **Precision (Positive Predictive Value)**: $\ge 90.0\%$
  - **F1-Score**: $\ge 90.0\%$
  - **Area Under the Receiver Operating Characteristic (AUROC)**: $\ge 90.0\%$ (target: $\ge 95.0\%$)
- **Prioritization of Genuine Generalization**: True out-of-domain generalization on completely held-out clinical sites (e.g. Leave-One-Hospital-Out testing on 100% held-out Shenzhen No. 3 People's Hospital) takes absolute precedence over in-distribution cross-validation accuracy or pooled multi-site scores.

---

## 3. Scientific Integrity & Anti-Shortcut Rules

Scientific validity and clinical truthfulness take precedence over cosmetic performance metrics. The project strictly enforces zero tolerance for methodological shortcuts or false claims.

### Anti-Shortcut Directives:
1. **The Confounder Hazard in `nih.zip`**:
   - Audit findings established that `nih.zip` is a synthetically assembled dataset where 100% of Normal radiographs originate from NIH ChestX-ray14 film scans (`00000023_000.png`), while 100% of TB radiographs originate from an external digital repository (`P10032C1X1.png`).
   - In `nih.zip`, the diagnostic label is 100% confounded with image acquisition source, sensor contrast, and border padding. Logistic regression on 6 brightness statistics separates classes with 83.7% accuracy, and a 16x16 pixel thumbnail yields 92.6% accuracy.
   - Any model trained naively on `nih.zip` memorizes scanner signatures rather than pulmonary tuberculosis lesions (cavities, apical infiltrates, consolidations).
2. **Prohibition of Multi-Site Pooling as Proof of Generalization**:
   - Pooling images from multiple hospitals into a single dataset and taking random or stratified train/val/test splits measures **in-domain interpolation**, not cross-hospital generalization.
   - Agents must never claim or imply that pooled multi-site evaluation proves external hospital generalization.
3. **No Metric Fabrication or Inconsistencies**:
   - Text reports must strictly match the underlying machine-readable JSON metrics. Never report idealized metrics (e.g., "100% concordance") that contradict underlying evaluation outputs.
4. **Honest Reporting of Failure Cases**:
   - False negative rates, discordant boundary cases, and performance drops on unseen equipment must be explicitly documented, analyzed, and mitigated.

---

## 4. Data Handling & Architectural Constraints

1. **Immutability of Raw Data**:
   - `data/raw/` is immutable and read-only. Source ZIP archives must never be modified, renamed, or overwritten.
2. **Strict Leave-One-Hospital-Out (LOHO) Isolation**:
   - When training for external generalization, the target evaluation hospital (e.g., Shenzhen) must be 100% isolated. Zero target hospital images, patient IDs, or pre-calculated statistics may exist in training or validation splits.
3. **Patient-Grouped Stratification**:
   - Splitting must always be grouped by unique patient identifier (`patient_id`). No patient may appear in more than one split ($Split_{train} \cap Split_{val} \cap Split_{test} = \emptyset$).
4. **Standardized Manifest Schema**:
   - Every processed dataset must contain a canonical `manifest.csv` with mandatory columns:
     ```text
     filename,label,split,patient_id,source,hospital
     ```
5. **Physical Hospital Segregation**:
   - Per ADR-006, independent hospital datasets must be materialized into dedicated filesystem directories: `data/processed_hospitals/{nih,shenzhen,montgomery}`.
6. **Anatomical Lung Segmentation & Apical Preservation**:
   - Preprocessing must isolate genuine lung parenchyma and remove 100% of non-lung background shortcuts (collimation borders, lead markers, letterboxes, neck/subdiaphragmatic tissue).
   - Apical lung domes must be strictly preserved to prevent clipping apical cavitations and infiltrates.

---

## 5. Experimental Standards & Statistical Rigor

1. **Strict Test-Split Locking**:
   - Decision thresholds ($\tau$), ensemble blend weights, and hyperparameter selections must be calibrated exclusively on training and validation splits.
   - The test split is locked and visited exactly once during final evaluation to guarantee unbiased statistical reporting.
2. **Comprehensive Clinical Biostatistics**:
   - Point estimates alone are insufficient. Evaluation pipelines must report:
     - DeLong 95% Confidence Intervals for AUROC.
     - Wilson Score Confidence Intervals for Sensitivity, Specificity, and Precision.
     - Brier Score and Expected Calibration Error (ECE).
     - Full confusion matrices at multiple operating cutoffs (standard 0.50, optimal Youden index, and calibrated WHO triage point).
3. **Reproducibility**:
   - All dataset generation, training, and evaluation scripts must enforce deterministic random seeding (`seed=42` by default), version-controlled TOML configurations, and explicit CLI interfaces.

---

## 6. Team Operating Principles & Governance Protocol

The project operates as an autonomous, multi-agent engineering swarm managed through **Herdr** (workspace `w19`).

```mermaid
flowchart TD
    User["User Directive"] --> Orch["tb-orchestrator (w19:p1)<br>Chief Orchestration & Governance"]
    
    subgraph Swarm["Herdr Specialist Swarm"]
        Arch["tb-architect (w19:p3)<br>Architecture & ADRs"]
        Data["tb-data-eng (w19:p4)<br>Pipelines & Datasets"]
        ML["tb-ml-eng (w19:p5)<br>Training & Checkpoints"]
        Eval["tb-eval-xai (w19:p6)<br>Diagnostic Evaluation & XAI"]
        QA["tb-qa-eng (w19:p7)<br>Regression Tests & Linting"]
        Doc["tb-doc-eng (w19:p8)<br>Documentation & Sync"]
        Res["tb-researcher (w19:p9)<br>Literature & Confounders"]
        Clin["tb-clinical-lead (w19:pA)<br>SaMD Regulatory & WHO TPP"]
        Domain["tb-domain-adapt (w19:pC)<br>DANN & Fourier Adaptation"]
        Seg["tb-seg-specialist (w19:pD)<br>Deep Lung Segmentation"]
        Biostat["tb-biostat (w19:pE)<br>DeLong CIs & Test Locking"]
    end

    subgraph Governance["Autonomous Quality Gate"]
        Judge["tb-judge (w19:pB)<br>Independent LLM-as-a-Judge"]
    end

    Orch --> Swarm
    Swarm --> Deliverables["Integrated Deliverables<br>(Code, Models, Reports)"]
    Deliverables --> Judge
    Judge -- "REJECTED (Score < 80 or Veto)" --> Orch
    Judge -- "APPROVED (Score >= 80 & Gen >= 90%)" --> Certified["Clinical SaMD Certification"]

    style Governance fill:#ffebee,stroke:#c62828,stroke-width:2px
    style Swarm fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```

### Team Roles & Responsibilities:
- **`tb-orchestrator` (`w19:p1`)**: Directs cross-functional execution, converts audit feedback into tasks, propagates governance context to newly spawned agents.
- **`tb-architect` (`w19:p3`)**: Software architecture, ADR enforcement, package layout.
- **`tb-data-eng` (`w19:p4`)**: Data pipelines, hospital segregation, manifest hygiene.
- **`tb-ml-eng` (`w19:p5`)**: Model architecture, training pipelines, Kubernetes GPU scheduling.
- **`tb-eval-xai` (`w19:p6`)**: Diagnostic metrics, Grad-CAM quadrant mapping.
- **`tb-qa-eng` (`w19:p7`)**: Pytest coverage, PEP 8 enforcement, regression safety.
- **`tb-doc-eng` (`w19:p8`)**: Technical writing, documentation/metrics consistency.
- **`tb-researcher` (`w19:p9`)**: Medical literature, shortcut auditing.
- **`tb-clinical-lead` (`w19:pA`)**: FDA 21 CFR 892.2050 dossier, clinical risk management.
- **`tb-domain-adapt` (`w19:pC`)**: Domain-adversarial training (DANN), Fourier domain adaptation (FDA).
- **`tb-seg-specialist` (`w19:pD`)**: Deep anatomical lung segmentation, apical preservation.
- **`tb-biostat` (`w19:pE`)**: DeLong 95% CIs, Wilson score intervals, test-split locking.
- **`tb-judge` (`w19:pB`)**: Independent auditor evaluating collective deliverables under the weighted rubric.

### The Evaluation–Feedback–Improvement Workflow:
1. **Implementation & Experimentation**: Orchestrator delegates tasks to specialized agents based on current sprint priorities.
2. **Deliverable Submission**: Integrated code, checkpoints, evaluation metrics, and reports are submitted to `tb-judge`.
3. **Independent Audit & Veto**:
   - `tb-judge` inspects raw code, manifests, logs, and JSON metrics against the 8-dimension weighted rubric ([JUDGE_RUBRIC_AND_GOVERNANCE.md](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/project-management/JUDGE_RUBRIC_AND_GOVERNANCE.md)).
   - **Passing Threshold**: Score $\ge \mathbf{80.0 / 100}$.
   - **Veto Triggers**: Critical leakage, invalid evaluation conflation, or shortcut reliance trigger immediate hard rejection regardless of score.
4. **Remediation & Re-Audit**: Orchestrator assigns corrective tasks to relevant agents and repeats the cycle until `tb-judge` officially certifies the deliverable.

---

## 7. Mandatory Execution Guidelines

### Code Quality & Engineering
- **PEP 8 Compliance**: Strict 79-character line limit and McCabe complexity $\le 10$ across all Python modules.
- **Typing**: Small, explicit, typed helpers and dataclasses for structured records.
- **Testing**: 100% test pass rate across the full regression suite (`pytest -q`) before any merge or deliverable submission.
- **Zero Raw Prints**: Production library code in `src/tb_detection_model/` must use `logging`, not bare `print()`.

### Documentation & Decisions
- **Decision Records**: Significant architectural changes or methodology shifts must be documented as Architecture Decision Records (ADRs) in `project-management/DECISIONS.md`.
- **Roadmap Sync**: Track all active, blocked, and completed tasks in `project-management/TASK_BOARD.md` and `project-management/ROADMAP.md`.
- **Markdown Standards**: Clean, technical GitHub-flavored markdown without decorative emojis. File links must use the `file://` scheme with basenames as link text.
