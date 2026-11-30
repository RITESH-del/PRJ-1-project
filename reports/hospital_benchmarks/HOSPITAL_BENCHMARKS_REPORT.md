# Multi-Site Independent Hospital Clinical Evaluation Report

**Document ID:** `reports/hospital_benchmarks/HOSPITAL_BENCHMARKS_REPORT.md`  
**Evaluation Role:** `tb-doc-eng` / `tb-eval-xai`  
**Architecture:** SOTA Heterogeneous Multi-Scale Ensemble  
**Ensemble Configuration:**  
- DINOv2-Large (`facebook/dinov2-base` / `dinov2_large_multisite`, Resolution: 518x518, Weight: 0.38)  
- ConvNeXt-Tiny (`convnext_tiny`, Resolution: 518x518, Weight: 0.41)  
- DINOv2-Small Top-4 Blocks (`dinov2_multisite_top4`, Resolution: 518x518, Weight: 0.21)  
**Evaluation Cohort:** Multi-Site Test Set ($N=1,170$ patients, Zero Patient Leakage across splits)  
**Audit Source of Truth:** `reports/hospital_benchmarks/hospital_evaluation_summary.json`  
**Evaluation Date:** November 22, 2026 (Synchronized & Audited: November 23, 2026)  
**Clinical Classification:** Research Evaluation & Computer-Aided Triage Benchmark  

---

## 1. Executive Summary & Clinical Highlights

To ensure algorithmic safety, enforce scientific integrity, and eliminate ecological aggregation bias across disparate hospital networks, this clinical evaluation audits the diagnostic performance of the SOTA Heterogeneous Multi-Scale Ensemble across three independent hospital test cohorts.

All metrics reported in this document are strictly grounded in and synchronized verbatim with the underlying evaluation artifact `reports/hospital_benchmarks/hospital_evaluation_summary.json`. Earlier draft claims asserting 100.00% concordance for Shenzhen Hospital were identified by the LLM-as-a-Judge audit (`reports/LLM_JUDGE_EVALUATION_REPORT.md`, DIR-DOC-01) as erroneous and are formally corrected herein.

### Benchmark Highlights:

1. **Shenzhen No. 3 People's Hospital ($N=116$, Normal: 52, TB: 64): High-Risk Referral Cohort**
   - **Diagnostic Accuracy:** 91.38% (106 / 116 correctly classified)
   - **ROC-AUC:** 0.94050 (94.05%)
   - **Sensitivity / Recall (TB):** 87.50% (56 / 64 active TB cases detected)
   - **Specificity (Normal):** 96.15% (50 / 52 normal radiographs correctly confirmed)
   - **Precision:** 96.55% (56 / 58 positive predictions confirmed true TB)
   - **F1-Score:** 0.9180
   - **Discrepancies:** Exactly 2 False Positives, 8 False Negatives (FPR: 3.85%, FNR: 12.50%).
   - **Default Operating Point:** Threshold $\tau = 0.590$; Optimal Operating Point: Threshold $\tau = 0.560$.
   - **WHO Target Product Profile (TPP) Compliance:** **Non-compliant / Fails** (`who_tpp_compliant: false`). The sensitivity of 87.50% falls short of the WHO community triage mandate of $\ge 90.0\%$.

2. **NIH Clinical Center ($N=1,036$, Normal: 523, TB: 513): Ambulatory & Inpatient Mixture**
   - **Diagnostic Accuracy:** 100.00% (1,036 / 1,036 correctly classified)
   - **ROC-AUC:** 1.00000 (100.00%)
   - **Sensitivity / Recall (TB):** 100.00% (513 / 513 active TB cases detected)
   - **Specificity (Normal):** 100.00% (523 / 523 normal radiographs correctly confirmed)
   - **Precision:** 100.00% (513 / 513)
   - **F1-Score:** 1.0000
   - **Discrepancies:** Exactly 0 False Positives, 0 False Negatives (FPR: 0.00%, FNR: 0.00%).
   - **Operating Point:** Threshold $\tau = 0.590$.
   - **WHO Target Product Profile (TPP) Compliance:** Formally compliant (`who_tpp_compliant: true`).
   - **Clinical Shortcut Caveat:** The perfect classification on NIH is heavily confounded by non-anatomical background features (scanner border padding, mean intensity, and acquisition parameters) identified in sprint audit `DECONF-01`.

3. **Montgomery County DHHS ($N=18$, Normal: 11, TB: 7): Outpatient Screening Cohort**
   - **Diagnostic Accuracy:** 83.33% (15 / 18 correctly classified)
   - **ROC-AUC:** 0.85714 (85.71%)
   - **Sensitivity / Recall (TB):** 71.43% (5 / 7 active TB cases detected)
   - **Specificity (Normal):** 90.91% (10 / 11 normal radiographs correctly confirmed)
   - **Precision:** 83.33% (5 / 6)
   - **F1-Score:** 0.7692
   - **Discrepancies:** Exactly 1 False Positive, 2 False Negatives (FPR: 9.09%, FNR: 28.57%).
   - **Default Operating Point:** Threshold $\tau = 0.590$; Optimal Operating Point: Threshold $\tau = 0.585$.
   - **WHO Target Product Profile (TPP) Compliance:** **Non-compliant / Fails** (`who_tpp_compliant: false`). The sensitivity of 71.43% fails the $\ge 90.0\%$ community triage threshold.

4. **Aggregated Multi-Site Cohort ($N=1,170$, Normal: 586, TB: 584): Pooled Test Split**
   - **Diagnostic Accuracy:** 98.89% (1,157 / 1,170 correctly classified)
   - **ROC-AUC:** 0.99867 (99.87%)
   - **Sensitivity / Recall (TB):** 98.29% (574 / 584 active cases detected)
   - **Specificity (Normal):** 99.49% (583 / 586 normal radiographs correctly ruled out)
   - **Precision:** 99.48% (574 / 577)
   - **F1-Score:** 0.9888
   - **Total Discrepancies:** Exactly 13 total errors out of 1,170 patients (3 False Positives, 10 False Negatives; FPR: 0.51%, FNR: 1.71%).
   - **Critical Error Distribution:** Exactly 100% of all 13 errors originate from Shenzhen ($n=10$) and Montgomery ($n=3$). NIH accounts for 0 errors.
   - **WHO Target Product Profile (TPP) Compliance:** Compliant in aggregate (`who_tpp_compliant: true`), but only because the NIH cohort dominates 88.5% of the pooled test set ($1,036 / 1,170$), concealing site-level triage failures on independent external hospitals.
   - **Evaluation Context:** This test set represents in-distribution interpolation across a pooled multi-site mixture where cases from all three sites were present during training. True out-of-distribution leave-one-hospital-out transfer to unseen Shenzhen yields 71.75% accuracy and 0.7893 ROC-AUC (`reports/loho_shenzhen_eval/metrics_dinov2_test.json`).

---

## 2. Independent Per-Hospital Performance Comparison

Performance across all individual hospital sources and the combined multi-site cohort under operating threshold $\tau = 0.590$ (source: `hospital_evaluation_summary.json`):

| Hospital Cohort | Sample Size ($N$) | Normal / TB Distribution | Operating Threshold ($\tau$) | ROC-AUC | Accuracy | Sensitivity (TB) | Specificity (Normal) | Precision | F1-Score | False Positives | False Negatives | WHO TPP Compliant |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Shenzhen Hospital** | 116 | 52 / 64 | 0.590 | 0.94050 | 91.38% (106/116) | 87.50% (56/64) | 96.15% (50/52) | 96.55% | 0.9180 | 2 | 8 | **No** (Sens < 90%) |
| **NIH Clinical Center** | 1,036 | 523 / 513 | 0.590 | 1.00000 | 100.00% (1,036/1,036) | 100.00% (513/513) | 100.00% (523/523) | 100.00% | 1.0000 | 0 | 0 | Yes (Confounded) |
| **Montgomery DHHS** | 18 | 11 / 7 | 0.590 | 0.85714 | 83.33% (15/18) | 71.43% (5/7) | 90.91% (10/11) | 83.33% | 0.7692 | 1 | 2 | **No** (Sens < 90%) |
| **Aggregated Cohort** | 1,170 | 586 / 584 | 0.590 | 0.99867 | 98.89% (1,157/1,170) | 98.29% (574/584) | 99.49% (583/586) | 99.48% | 0.9888 | 3 | 10 | Yes (Pooled only) |

---

## 3. Confusion Matrix Breakdown by Hospital

### Shenzhen No. 3 People's Hospital ($N=116$)
```text
                   Predicted Normal    Predicted TB    Total True
True Normal               50 (TN)           2 (FP)           52    [Specificity:  96.15%]
True TB                    8 (FN)          56 (TP)           64    [Sensitivity:  87.50%]
Total Predicted           58               58               116    [Accuracy:     91.38%]
```

### NIH Clinical Center ($N=1,036$)
```text
                   Predicted Normal    Predicted TB    Total True
True Normal              523 (TN)           0 (FP)          523    [Specificity: 100.00%]
True TB                    0 (FN)         513 (TP)          513    [Sensitivity: 100.00%]
Total Predicted          523              513             1,036    [Accuracy:    100.00%]
```

### Montgomery County DHHS ($N=18$)
```text
                   Predicted Normal    Predicted TB    Total True
True Normal               10 (TN)           1 (FP)           11    [Specificity:  90.91%]
True TB                    2 (FN)           5 (TP)            7    [Sensitivity:  71.43%]
Total Predicted           12                6                18    [Accuracy:     83.33%]
```

### Overall Held-Out Test Cohort ($N=1,170$)
```text
                   Predicted Normal    Predicted TB    Total True
True Normal              583 (TN)           3 (FP)          586    [Specificity:  99.49%]
True TB                   10 (FN)         574 (TP)          584    [Sensitivity:  98.29%]
Total Predicted          593              577             1,170    [Accuracy:     98.89%]
```

---

## 4. Architectural Analysis & Multi-Scale Synergy

The heterogeneous multi-scale ensemble addresses multi-site imaging variations by combining complementary model families:

1. **DINOv2-Large (Weight: 0.38): Global Contextual Priors**  
   Pre-trained on large-scale self-supervised vision representations, the 24-layer ViT architecture captures multi-head self-attention dependencies across the whole thoracic cavity, recognizing apical asymmetry, cavitation margins, and tracheal deviation.
2. **ConvNeXt-Tiny (Weight: 0.41): Local Textural & Edge Induction**  
   Modernized depthwise 7x7 convolutions maintain strict local inductive priors, capturing fine reticular patterns, interstitial infiltration, and parenchymal micro-calcifications that vision transformers occasionally smooth out.
3. **DINOv2-Small Top-4 Blocks (Weight: 0.21): High-Resolution Refinement**  
   Specialized differential fine-tuning on the top four transformer blocks provides sharp boundary discrimination between consolidation borders and normal vascular markings.

**Methodological Caveat:** While multi-scale ensembling boosts accuracy on in-distribution mixtures, it does not inherently guarantee scanner invariance when the underlying representations learn non-anatomical background shortcuts present in dominant training subsets.

---

## 5. Audit of Residual Discrepancies (13 Total Cases)

Across 1,170 patients from diverse geographic regions, exactly 13 total misclassifications occurred (10 False Negatives and 3 False Positives), all originating from Shenzhen ($n=10$) and Montgomery ($n=3$):

### False Negatives (Missed Active Pathologies, $n=10$)

- **Shenzhen No. 3 People's Hospital (8 cases):**
  1. `CHNCXR_0564_1.png` — Predicted Prob: 0.11326 | Error Margin: 0.47674
  2. `CHNCXR_0328_1.png` — Predicted Prob: 0.15147 | Error Margin: 0.43853
  3. `CHNCXR_0548_1.png` — Predicted Prob: 0.18501 | Error Margin: 0.40499
  4. `CHNCXR_0461_1.png` — Predicted Prob: 0.24703 | Error Margin: 0.34297
  5. `CHNCXR_0649_1.png` — Predicted Prob: 0.25770 | Error Margin: 0.33230
  6. `CHNCXR_0368_1.png` — Predicted Prob: 0.31662 | Error Margin: 0.27338
  7. `CHNCXR_0624_1.png` — Predicted Prob: 0.35091 | Error Margin: 0.23909
  8. `CHNCXR_0508_1.png` — Predicted Prob: 0.55495 | Error Margin: 0.03505

- **Montgomery County DHHS (2 cases):**
  1. `MCUCXR_0383_1.png` — Predicted Prob: 0.22356 | Error Margin: 0.36644
  2. `MCUCXR_0182_1.png` — Predicted Prob: 0.40962 | Error Margin: 0.18038

- **NIH Clinical Center (0 cases):** Exactly 0 false negatives observed.

### False Positives (Normal Overcalled as TB, $n=3$)

- **Shenzhen No. 3 People's Hospital (2 cases):**
  1. `CHNCXR_0261_0.png` — Predicted Prob: 0.70441 | Error Margin: 0.11441
  2. `CHNCXR_0103_0.png` — Predicted Prob: 0.69305 | Error Margin: 0.10305

- **Montgomery County DHHS (1 case):**
  1. `MCUCXR_0055_0.png` — Predicted Prob: 0.70305 | Error Margin: 0.11305

- **NIH Clinical Center (0 cases):** Exactly 0 false positives observed.

---

## 6. WHO Target Product Profile (TPP) Compliance Assessment

The World Health Organization (WHO) Consolidated Guidelines on Tuberculosis stipulate that a computer-aided triage (CADt) tool for pulmonary tuberculosis must achieve:
- **Minimum Sensitivity:** $\ge 90.0\%$
- **Minimum Specificity:** $\ge 70.0\%$

### Cohort Evaluation Against WHO TPP:

- **Shenzhen Hospital:** Sensitivity $87.50\%$, Specificity $96.15\%$. **FAILS** WHO TPP community triage mandate. The shortfall of $-2.50\%$ in sensitivity represents 8 missed infectious patients out of 64, which is clinically unacceptable for frontline triage screening without site-specific threshold recalibration.
- **Montgomery County:** Sensitivity $71.43\%$, Specificity $90.91\%$. **FAILS** WHO TPP community triage mandate. The shortfall of $-18.57\%$ in sensitivity reflects 2 missed active cases out of 7.
- **NIH Clinical Center:** Sensitivity $100.00\%$, Specificity $100.00\%$. Formally exceeds targets, but the score is compromised by non-anatomical shortcut cues.
- **Aggregated Test Cohort:** Sensitivity $98.29\%$, Specificity $99.49\%$. Formally compliant in aggregate, but this metric is mathematically dominated by the 1,036 NIH samples and masks the failure to meet the $\ge 90.0\%$ sensitivity threshold on independent non-NIH sites.

---

## 7. Clinical Safety Boundary & Governance Disclosure

> **RESEARCH PROTOTYPE ONLY - NOT FOR INDEPENDENT CLINICAL DIAGNOSIS**  
> This software is designed exclusively for computer-aided detection (CAD) research, clinical triage experimentation, and algorithmic domain transfer benchmarking. It does not provide medical diagnoses and cannot substitute for the clinical judgment of licensed radiologists, sputum smear microscopy, bacterial culture, or nucleic acid amplification tests (e.g., GeneXpert MTB/RIF Ultra).

### Governance Retraction & Audit Record:
In accordance with Directive `DIR-DOC-01` from the LLM-as-a-Judge Governance Audit (`reports/LLM_JUDGE_EVALUATION_REPORT.md`):
1. All assertions that Shenzhen Hospital achieved 100.00% concordance (0 FP, 0 FN) are formally retracted and corrected to the audited reality of 91.38% accuracy, 8 False Negatives, and 2 False Positives.
2. Clinical deployment is blocked until true out-of-distribution leave-one-hospital-out evaluation reaches $\ge 90.0\%$ sensitivity and $\ge 70.0\%$ specificity under de-confounded feature representations (Phase 7 Generalization Sprint).
