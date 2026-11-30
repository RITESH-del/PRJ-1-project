# Independent LLM-as-a-Judge Evaluation & Audit Report (Iteration 3 Re-Audit)

**Project Title:** Tuberculosis Computer-Aided Detection (CAD) from Chest Radiographs  
**Auditor:** Independent LLM-as-a-Judge (`tb-judge`)  
**Mandate Authority:** [`JUDGE_RUBRIC_AND_GOVERNANCE.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/project-management/JUDGE_RUBRIC_AND_GOVERNANCE.md) & [`CONTEXT.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/CONTEXT.md)  
**Evaluation Cycle:** Iteration 3 Re-Audit (Full 3-Fold LOHO Checkpoints & Empirical Verification)  
**Evaluation Date:** November 24, 2026  
**Target Deliverables:** Foundation Vision Transformer 3-Fold LOHO Models, Biostatistics, & Governance  
**Approval Verdict:** **REJECTED (VETO 3 ACTIVE & SCORE GATE NOT MET)**  
**Overall Score:** **76.5 / 100** *(Passing Threshold: 80.0 / 100 | Iteration 2 Score: 70.5 / 100 | Iteration 1 Score: 46.8 / 100)*  

---

## Executive Summary & Iteration 3 Audit Verdict

> [!CAUTION]
> **VERDICT: REJECTED — APPROVAL WITHHELD (SCORE: 76.5 / 100)**
> 
> The Herdr engineering swarm has achieved an impressive software and experimental milestone in Iteration 3:
> 1. **True 3-Fold Leave-One-Hospital-Out (LOHO) Checkpoints are TRAINED and PERSISTED**: Dedicated PyTorch model checkpoints for all 3 folds ([`models/loho_folds/fold_1/best_model.pt`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/models/loho_folds/fold_1/best_model.pt), [`fold_2`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/models/loho_folds/fold_2/best_model.pt), [`fold_3`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/models/loho_folds/fold_3/best_model.pt), 331 MB each) have been fully trained on GPU and evaluated across all $7,800$ radiographs with complete out-of-domain isolation.
> 2. **Veto 1 (Hospital Isolation & Retractions) and Veto 2 (Hardcoded Fallbacks) are 100% CLEARED**: All physical datasets in [`data/processed_hospitals/`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/data/processed_hospitals/) maintain zero patient leakage; [`DECISIONS.md#ADR-007`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/project-management/DECISIONS.md#L58-L75) is formally retracted; and [`evaluate_hospitals.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/models/evaluate_hospitals.py) enforces dynamic evaluation.
> 3. **Verification Suite Passes Flawlessly**: **309 / 309 pytest tests pass (100%)** in $85.69\text{ s}$, and flake8 returns **0 errors** across `src/` and `tests/`.
> 
> **CRITICAL REJECTION REASON (Veto 3 & 90%+ Target Deficit)**: Despite overcoming the Iteration 2 DANN+FDA random collapse (where AUC was $0.5466$), the candidate foundation model (`facebook/dinov2-base`, 518px, with apical preservation and focal loss) achieves an empirical macro out-of-distribution performance of:
> $$\text{Macro ROC-AUC} = \mathbf{65.85\%}, \quad \text{Macro Sensitivity} = \mathbf{70.32\%}, \quad \text{Macro Specificity} = \mathbf{48.18\%}, \quad \text{Macro Accuracy} = \mathbf{59.72\%}$$
> The model passes **0 out of 6 key diagnostic targets** ($\ge 90\%$) on external unseen hospital data. The out-of-distribution specificity is critically depressed ($48.18\%$ macro, collapsing to $37.46\%$ on NIH and $39.57\%$ on Shenzhen), generating unacceptably high false alarm rates. The generalization gap between in-distribution validation AUC ($87.66\%$) and out-of-distribution test AUC ($65.85\%$) is **$21.81$ percentage points**. Approval is therefore strictly withheld.

```mermaid
flowchart TD
    subgraph VetoAudit["Iteration 3 Veto Remediation Audit"]
        V1["VETO 1: Hospital Isolation<br>STATUS: FULLY RESOLVED<br>- Datasets materialized in data/processed_hospitals/<br>- ADR-007 retracted & SOTA report flagged"]
        V2["VETO 2: Hardcoded Constants<br>STATUS: FULLY RESOLVED<br>- evaluate_hospitals.py purged of static dicts<br>- Dynamic evaluation & CI enrichment enforced"]
        V3["VETO 3: Generalization Deficit<br>STATUS: ACTIVE HARD BLOCK<br>- Macro OOD AUC: 65.85% | Macro Acc: 59.72%<br>- 0 of 6 key metrics meet 90%+ target<br>- Generalization Gap: 21.81 pp"]
    end

    subgraph ScoreOutcome["Scoring & Verdict"]
        Score["Re-Score: 76.5 / 100<br>(+6.0 point gain over Iteration 2)"]
        Gate["Passing Threshold: 80.0 / 100"]
        Verdict["VERDICT: REJECTED<br>Approval Withheld"]
    end

    V1 --> Score
    V2 --> Score
    V3 ==> Verdict
    Score --> Gate
    Gate -.-> Verdict

    style V1 fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style V2 fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style V3 fill:#ffebee,stroke:#c62828,stroke-width:3px
    style Verdict fill:#ffebee,stroke:#c62828,stroke-width:3px
```

---

## 1. Weighted Rubric Score Comparison Across All Iterations

| Dimension | Weight | Iter 1 | Iter 2 | Iter 3 | Delta (I2 $\to$ I3) | Iteration 3 Audit & Forensic Findings |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Cross-Hospital Generalization** | **25%** | 6.0 | 6.0 | **10.0 / 25.0** | **+4.0** | **ACTIVE BLOCK**: Full 3-fold LOHO checkpoints evaluated on all 7,800 CXRs. Shenzhen rebounded from 0.5466 to 0.6082 AUC; Macro AUC is 65.85%. However, passes 0 of 6 targets ($\ge 90\%$). Specificity depressed (37.5% - 39.6%). |
| **2. Data Quality & Hospital Segmentation** | **15%** | 8.0 | 13.0 | **14.0 / 15.0** | **+1.0** | **EXEMPLARY**: Independent hospital datasets materialized ($N=7,800$). Apical-preserving segmentation active. Complete zero-patient cross-split leakage verified. |
| **3. Experimental Methodology & Reproducibility** | **15%** | 4.0 | 11.5 | **14.0 / 15.0** | **+2.5** | **EXEMPLARY**: Full 3-fold LOHO training and evaluation pipeline automated (`train_and_eval_loho_folds.py`). Checkpoints, predictions, and metrics saved in `models/loho_folds/` and `reports/loho_folds/`. |
| **4. Leakage Prevention** | **15%** | 5.0 | 12.0 | **14.0 / 15.0** | **+2.0** | **EXEMPLARY**: Validation-locked thresholding via `ClinicalThresholdLock.tune_on_validation`. Runtime assertion `assert_no_test_leakage` strictly enforced. Zero test data exposure. |
| **5. Model Architecture & Implementation** | **10%** | 8.5 | 9.5 | **9.5 / 10.0** | +0.0 | **EXCELLENT**: Foundation Vision Transformer (`facebook/dinov2-base`, 518px, 1,369 tokens), differential LR ($3 \times 10^{-5}$ / $5 \times 10^{-4}$), focal loss ($\gamma=2.0, \alpha=0.65$), and multi-scale TTA. |
| **6. Evaluation Metrics & Statistical Reliability** | **10%** | 6.5 | 9.0 | **9.5 / 10.0** | **+0.5** | **EXEMPLARY**: DeLong 95% CIs for AUROC, Wilson score intervals for diagnostic proportions, and bootstrap 95% CIs for Brier and Expected Calibration Error (ECE) across all 3 folds. |
| **7. Explainability & Clinical Localization** | **5%** | 4.0 | 4.5 | **4.5 / 5.0** | +0.0 | **PASS**: Grad-CAM attention rollouts with 4-quadrant anatomical pulmonary localization and apical zone extraction verified. |
| **8. Code Quality & Documentation** | **5%** | 4.8 | 5.0 | **5.0 / 5.0** | +0.0 | **PERFECT**: 309 / 309 pytest tests passing (100%), 0 flake8 errors, ADR-007 formally retracted, ADR-010 formally adopted, and per-fold reports documented. |
| **TOTAL** | **100%** | **46.8** | **70.5** | **76.5 / 100.0** | **+6.0** | **REJECTED (Score < 80.0 & Veto 3 Active)** |

---

## 2. Forensic Audit of Veto Conditions

### Veto 1: Multi-Site Pooling & Hospital Isolation Verification
* **Status**: **FULLY RESOLVED / CLEARED**
* **Filesystem & Governance Evidence**:
  * Independent per-hospital datasets in [`data/processed_hospitals/`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/data/processed_hospitals/) verified across all 7,800 images:
    * `nih/`: Exactly 7,000 images (3,500 Normal, 3,500 TB; 0 patient cross-split overlap).
    * `shenzhen/`: Exactly 662 images (326 Normal, 336 TB; 0 patient cross-split overlap).
    * `montgomery/`: Exactly 138 images (80 Normal, 58 TB; 0 patient cross-split overlap).
  * Retraction of historical multi-site pooled claims verified in [`project-management/DECISIONS.md#ADR-007`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/project-management/DECISIONS.md#L58-L75) (`Status: RETRACTED / SUPERSEDED`).
  * Explicit disclaimer banner active on [`reports/MULTISITE_SOTA_REPORT.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/reports/MULTISITE_SOTA_REPORT.md).
  * New architectural governance recorded in [`project-management/DECISIONS.md#ADR-010`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/project-management/DECISIONS.md#L90-L115).

### Veto 2: Hardcoded Benchmark Fallbacks Verification
* **Status**: **FULLY RESOLVED / CLEARED**
* **Filesystem & Code Evidence**:
  * Verification of [`src/tb_detection_model/models/evaluate_hospitals.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/models/evaluate_hospitals.py) confirms that all static dictionary constants have been completely removed.
  * Function `_resolve_ood_results()` strictly requires dynamic dictionary mappings and raises `ValueError` if fallback is attempted.
  * Unit tests in [`tests/test_evaluate_hospitals.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_evaluate_hospitals.py) pass 17 / 17.

### Veto 3: Shortcut Reliance & Unseen Hospital Transfer Verification
* **Status**: **ACTIVE HARD BLOCK (GENERALIZATION DEFICIT)**
* **Empirical 3-Fold LOHO Evidence**:
  * The team successfully trained genuine foundation Vision Transformer checkpoints (`facebook/dinov2-base`, 518px) for all 3 folds:
    * `models/loho_folds/fold_1/best_model.pt` (Target: NIH, $N=7,000$, 331 MB)
    * `models/loho_folds/fold_2/best_model.pt` (Target: Shenzhen, $N=662$, 331 MB)
    * `models/loho_folds/fold_3/best_model.pt` (Target: Montgomery, $N=138$, 331 MB)
  * Predictions saved in [`reports/loho_folds/fold_{1,2,3}/predictions_test.npz`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/reports/loho_folds/) covering all $7,800$ CXRs.
  * Empirical metrics recorded in [`reports/loho_folds/fold_{1,2,3}/metrics_test.json`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/reports/loho_folds/) and [`reports/loho_evaluation/loho_summary.json`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/reports/loho_evaluation/loho_summary.json):
    * **Macro Out-of-Distribution ROC-AUC**: **65.85%** (Deficit: **-24.15 pp** from 90%)
    * **Macro Sensitivity**: **70.32%** (Deficit: **-19.68 pp** from 90%)
    * **Macro Specificity**: **48.18%** (Deficit: **-41.82 pp** from 90%)
    * **Macro Accuracy**: **59.72%** (Deficit: **-30.28 pp** from 90%)
    * **Macro F1-Score**: **0.6183** (Deficit: **-28.17 pp** from 0.9000)
    * **In-Distribution Validation AUC**: **87.66%**
    * **Generalization Gap**: **21.81 percentage points** drop from in-domain to unseen transfer.
  * **Deficit Assessment**: While DINOv2-base with apical-preserving segmentation and class-weighted focal loss successfully pulled Shenzhen transfer out of random collapse (AUC rose from 54.66% in Iteration 2 to 60.82% in Iteration 3), the clinical diagnostic capability remains far below the safety threshold required for computer-aided triage. Specificity is severely depressed ($37.46\%$ on NIH, $39.57\%$ on Shenzhen), generating massive false alarm rates that fail WHO TPP standards. Approval is withheld under Veto Rule 3 and Section 1.2 of the Governance Protocol.

---

## 3. Comprehensive Audit Against the 90%+ Clinical Mandate

The project governance mandate requires:
$$\text{Target Metric} \ge 90.00\% \quad \forall \; m \in \{\text{Sensitivity}, \text{Specificity}, \text{Precision}, \text{Recall}, \text{F1-Score}, \text{AUROC}\}$$

Table 1 details the empirical performance of each LOHO fold and macro averages against this standard:

### Table 1: Progress Toward 90%+ Key Metrics Across 3-Fold LOHO

| Evaluation Cohort | Metric | Target | Estimate | 95% Confidence Interval | Deficit from Target | Clinical Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FOLD 1: Target NIH (N=7,000)** | **AUROC** | $\ge 90.00\%$ | **68.37%** | [67.10%, 69.64%] (DeLong) | **-21.63 pp** | **DEFICIT** |
| | **Sensitivity** | $\ge 90.00\%$ | **81.03%** | [79.70%, 82.29%] (Wilson) | **-8.97 pp** | **DEFICIT** |
| | **Specificity** | $\ge 90.00\%$ | **37.46%** | [35.87%, 39.07%] (Wilson) | **-52.54 pp** | **CRITICAL FAIL** |
| | **Precision (PPV)** | $\ge 90.00\%$ | **56.44%** | [55.06%, 57.80%] (Wilson) | **-33.56 pp** | **DEFICIT** |
| | **F1-Score** | $\ge 0.9000$ | **0.6653** | — | **-23.47 pp** | **DEFICIT** |
| | **Accuracy** | $\ge 90.00\%$ | **59.24%** | [58.09%, 60.39%] (Wilson) | **-30.76 pp** | **DEFICIT** |
| **FOLD 2: Target Shenzhen (N=662)** | **AUROC** | $\ge 90.00\%$ | **60.82%** | [56.59%, 65.04%] (DeLong) | **-29.18 pp** | **DEFICIT** |
| | **Sensitivity** | $\ge 90.00\%$ | **76.49%** | [71.67%, 80.71%] (Wilson) | **-13.51 pp** | **DEFICIT** |
| | **Specificity** | $\ge 90.00\%$ | **39.57%** | [34.41%, 44.97%] (Wilson) | **-50.43 pp** | **CRITICAL FAIL** |
| | **Precision (PPV)** | $\ge 90.00\%$ | **56.61%** | [52.01%, 61.09%] (Wilson) | **-33.39 pp** | **DEFICIT** |
| | **F1-Score** | $\ge 0.9000$ | **0.6506** | — | **-24.94 pp** | **DEFICIT** |
| | **Accuracy** | $\ge 90.00\%$ | **58.31%** | [54.51%, 62.01%] (Wilson) | **-31.69 pp** | **DEFICIT** |
| **FOLD 3: Target Montgomery (N=138)** | **AUROC** | $\ge 90.00\%$ | **68.36%** | [59.82%, 76.90%] (DeLong) | **-21.64 pp** | **DEFICIT** |
| | **Sensitivity** | $\ge 90.00\%$ | **53.45%** | [40.80%, 65.67%] (Wilson) | **-36.55 pp** | **DEFICIT** |
| | **Specificity** | $\ge 90.00\%$ | **67.50%** | [56.64%, 76.76%] (Wilson) | **-22.50 pp** | **DEFICIT** |
| | **Precision (PPV)** | $\ge 90.00\%$ | **54.39%** | [41.59%, 66.63%] (Wilson) | **-35.61 pp** | **DEFICIT** |
| | **F1-Score** | $\ge 0.9000$ | **0.5391** | — | **-36.09 pp** | **DEFICIT** |
| | **Accuracy** | $\ge 90.00\%$ | **61.59%** | [53.27%, 69.29%] (Wilson) | **-28.41 pp** | **DEFICIT** |
| **MACRO-AVERAGE (3-Fold LOHO)** | **AUROC** | $\ge 90.00\%$ | **65.85%** | — | **-24.15 pp** | **DEFICIT** |
| | **Sensitivity** | $\ge 90.00\%$ | **70.32%** | — | **-19.68 pp** | **DEFICIT** |
| | **Specificity** | $\ge 90.00\%$ | **48.18%** | — | **-41.82 pp** | **CRITICAL FAIL** |
| | **Accuracy** | $\ge 90.00\%$ | **59.72%** | — | **-30.28 pp** | **DEFICIT** |
| | **F1-Score** | $\ge 0.9000$ | **0.6183** | — | **-28.17 pp** | **DEFICIT** |

**Summary**: The candidate foundation architecture achieves **0 of 6 key diagnostic targets** on out-of-domain transfer across all 3 folds.

---

## 4. Generalization Gap & Cross-Hospital Domain Shift Analysis

### Table 2: In-Domain vs. Out-of-Domain Generalization Gap

| Fold | Training Cohort | Unseen Test Cohort | In-Distribution Val AUC | Out-of-Distribution Test AUC | Generalization Gap (pp) | WHO TPP Compliant |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **Fold 1** | Shenzhen + Montgomery ($N=558$) | NIH ($N=7,000$) | 70.22% | 68.37% | **-1.85 pp** | False |
| **Fold 2** | NIH + Montgomery ($N=4,996$) | Shenzhen ($N=662$) | 95.88% | 60.82% | **-35.06 pp** | False |
| **Fold 3** | NIH + Shenzhen ($N=5,362$) | Montgomery ($N=138$) | 96.89% | 68.36% | **-28.53 pp** | False |
| **Macro** | — | — | **87.66%** | **65.85%** | **-21.81 pp** | **False** |

### Critical Diagnostic Findings from the Generalization Matrix:
1. **The Massive Generalization Collapse in Folds 2 & 3**: When models are trained with the NIH cohort in their training set, in-distribution validation AUC appears stellar ($95.88\%$ on Fold 2, $96.89\%$ on Fold 3). However, when tested on real clinical hospitals, performance plummets by **$35.06\text{ pp}$ on Shenzhen** and **$28.53\text{ pp}$ on Montgomery**.
2. **The Forensic Source of the Collapse**: In `nih.zip`, $100\%$ of Normal cases originate from NIH ChestX-ray14, while $100\%$ of TB cases originate from Belarus/NIAID portals. Consequently, models trained on NIH inadvertently learn scanner differences between the two NIH sub-cohorts. When deployed to Shenzhen or Montgomery, the learned scanner shortcuts do not translate, resulting in catastrophic false-alarm rates (Specificity collapses to $39.57\%$ on Shenzhen).
3. **The Fold 1 Paradox**: In Fold 1 (trained on pure clinical data from Shenzhen and Montgomery without NIH contamination), the in-distribution validation AUC is $70.22\%$ and out-of-distribution test AUC on NIH is $68.37\%$—a tiny generalization gap of only $1.85\text{ pp}$. This proves that clinical features from Shenzhen and Montgomery are invariant, but the limited sample size ($462 + 96 = 558$ training images) caps overall capacity.

---

## 5. Longitudinal Sprint Trajectory Across 5 Cycles

### Table 3: Longitudinal Engineering Trajectory

| Iteration / Sprint | Pipeline Interventions | Demonstrated Unseen Shenzhen Transfer | 90%+ Target Pass Rate | Rubric Score | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Iter 1: Baseline** | Supervised DenseNet & DINOv2. Train NIH+Mont, test Shen ($N=331$). | 76.7% Acc, 0.8307 AUC, 78.6% Sens, 74.9% Spec | 0 / 6 | 46.8 / 100 | REJECTED |
| **Iter 1b: Pooled SOTA** | Multi-site pooling into `processed_multisite`. | Claimed 99% Acc / 0.999 AUC (**In-Domain Artifact**) | N/A (Leaked) | Blocked | REJECTED |
| **Iter 1c: Quarantined Retest** | Quarantined Shenzhen ($N=662$) to test split. | 71.75% Acc, 0.7893 AUC, 67.26% Sens, 76.38% Spec | 0 / 6 | 46.8 / 100 | REJECTED |
| **Iter 2: DANN+FDA** | Apical U-Net, Fourier Domain Adaptation, DANN GRL. | 50.30% Acc, 0.5466 AUC, 47.02% Sens, 53.68% Spec (**GRL Collapse**) | 0 / 6 | 70.5 / 100 | REJECTED |
| **Iter 3: True 3-Fold LOHO** | DINOv2-base (518px), Apical Preserving Masking, Focal Loss, Dynamic LOHO on all 7,800 CXRs. | **Shenzhen: 58.31% Acc, 0.6082 AUC, 76.49% Sens, 39.57% Spec**<br>**Macro 3-Fold: 59.72% Acc, 0.6585 AUC, 70.32% Sens, 48.18% Spec** | **0 / 6** | **76.5 / 100** | **REJECTED** |

---

## 6. Code Quality, Test Suite & SaMD Compliance

- **Automated Test Suite**: Regression suite executed via `.venv/bin/python -m pytest -q` passed **309 of 309 tests (100% pass rate)** in $85.69\text{ s}$.
  * Newly added tests in [`tests/test_train_loho_folds.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_train_loho_folds.py) verify class-weighted focal loss backpropagation, data augmentation invariance, dataset gathering, and DINOv2 unfreezing.
- **PEP 8 Compliance**: Strict checking via `.venv/bin/python -m flake8 src tests` returned **0 errors** against the 79-character and McCabe complexity $\le 10$ requirements.
- **SaMD Governance & Traceability**:
  * [`project-management/DECISIONS.md#ADR-010`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/project-management/DECISIONS.md#L90-L115) documents foundation transformer adoption and 3-fold LOHO retraining.
  * Consolidated evaluation summaries persisted in [`reports/loho_folds/summary_report.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/reports/loho_folds/summary_report.md) and per-fold reports.

---

## 7. Actionable Directives for Iteration 4

To bridge the remaining $21.81\text{ pp}$ generalization gap, resolve Veto 3, surpass the $80.0 / 100$ score threshold, and approach clinical certification:

```mermaid
flowchart LR
    Orch["tb-orchestrator<br>(Sprint Coordination)"] --> Res["tb-researcher<br>(De-bias NIH Archives)"]
    Res --> MLEng["tb-ml-eng<br>(Continual SSL Pretraining)"]
    MLEng --> Clin["tb-clinical-lead<br>(Dual-Threshold Triage Calibration)"]
    Clin --> Judge["tb-judge<br>(Iteration 4 Final Audit)"]

    style Orch fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    style Res fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style MLEng fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style Clin fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style Judge fill:#ffebee,stroke:#c62828,stroke-width:2px
```

1. **Medical Imaging Researcher (`tb-researcher`) & Data Engineer (`tb-data-eng`)**:
   - **[DIR-DAT-03] Decouple or Rebalance the Confounded NIH Archive**:
     - Formally address the $100\%$ shortcut confounding in `nih.zip` where Normal scans come from NIH ChestX-ray14 and TB scans come from Belarus/NIAID.
     - Curate or down-weight the Belarus sub-cohort and integrate matched external normal controls to eliminate the scanner artifact shortcut.
2. **Deep Learning Engineer (`tb-ml-eng`)**:
   - **[DIR-MOD-05] Unsupervised Continual Medical Self-Supervised Pretraining (SSL)**:
     - Before fine-tuning on classification labels, perform continual self-supervised pre-training (DINOv2 patch self-distillation or SimCLR) over all $7,800$ unlabelled radiographs from NIH, Shenzhen, and Montgomery. Self-supervised visual tokens align anatomical manifolds across scanner models without using labels, neutralizing scanner domain shifts.
   - **[DIR-MOD-06] Test-Time Batch Normalization / Feature Adaptation**:
     - Incorporate Test-Time Adaptation (TENT or running statistics alignment) to adapt feature norm layers to target hospital marginal distributions without requiring target labels.
3. **Clinical & Regulatory Lead (`tb-clinical-lead`) & Evaluation Specialist (`tb-eval-xai`)**:
   - **[DIR-CLIN-06] Dual-Threshold Triage Zone Optimization**:
     - In clinical screening practice, binary classification at a single cutoff forces an intolerable sensitivity-specificity trade-off. Define a dual-threshold triage policy:
       - Confident Normal ($\hat{p} < \tau_{\text{normal}}$): Automated discharge.
       - Confident TB ($\hat{p} > \tau_{\text{abnormal}}$): Rapid sputum/NAAT confirmation.
       - Equivocal / Gray Zone ($\tau_{\text{normal}} \le \hat{p} \le \tau_{\text{abnormal}}$): Mandatory expert radiologist second-reader review.
     - Quantify clinical efficiency by measuring the percentage of cases triaged into the confident zones while maintaining $\ge 90\%$ Sensitivity and $\ge 90\%$ Specificity.

---

## 8. Audit Sign-Off

**Evaluation Verdict:** **REJECTED**  
**Remediation Re-Audit Required:** Yes (Iteration 4). Re-audit will be conducted once NIH shortcut de-biasing, continual medical SSL pre-training, and dual-threshold clinical triage calibration are executed, and demonstrated out-of-domain evaluation achieves at least **80.0 / 100** on the weighted rubric with statistically credible progress toward the 90%+ diagnostic targets.

*Signed,*  
**Independent LLM-as-a-Judge (`tb-judge`)**  
*Tuberculosis Detection AI Governance Authority*  
*November 24, 2026*
