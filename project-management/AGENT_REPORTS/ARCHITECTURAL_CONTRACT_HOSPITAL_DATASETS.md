# Architectural Contract: Independent Multi-Hospital Datasets, Manifest Schemas, and LOHO Evaluation Protocol

**Document Version:** 1.0.0  
**Author:** Software Architect Agent (`tb-architect`)  
**Stakeholders:** Data Engineer (`tb-data-eng`), ML Engineer (`tb-ml-eng`), Evaluation & XAI Specialist (`tb-eval-xai`), Chief Orchestrator  
**Date:** November 22, 2026  
**Status:** APPROVED / MANDATORY  
**Target Path:** `data/processed_hospitals/{nih,shenzhen,montgomery}`  

---

## 1. Executive Summary & Clinical Rationale

### 1.1 Clinical & Regulatory Problem Statement
Aggregating disparate chest X-ray cohorts (e.g., NIH Clinical Center, Shenzhen No. 3 People's Hospital, Montgomery County Chest Clinic) into a single monolithic training and testing pool introduces severe clinical confounding:
1. **Shortcut Learning & Confounding:** Deep vision backbones inadvertently learn scanner-specific transfer functions, detector noise characteristics, collimation boundaries, and hospital-specific demographic opacities instead of genuine pulmonary pathology.
2. **Masked Generalization Failure:** A model reporting 98%+ on a pooled multi-site test split can suffer catastrophic domain collapse (dropping to 70% or lower) when evaluated on an external clinic with differing patient demographics or acquisition hardware.
3. **Regulatory Non-Compliance (WHO / FDA CAD Guidelines):** WHO Target Product Profiles (TPP) and FDA CAD/CADt guidance require disaggregated performance reporting by acquisition site, demographic subgroup, and external out-of-domain cohorts.

### 1.2 Architectural Objective
Establish formal, binding architectural contracts across **Data Engineering (`data-eng`)**, **Machine Learning (`ml-eng`)**, and **Evaluation/XAI (`eval-xai`)** to:
1. Maintain **independent, fully decoupled hospital-wise datasets** (`nih`, `shenzhen`, `montgomery`) under `data/processed_hospitals/`.
2. Enforce a **unified manifest schema** with strict patient ID namespacing and 100% zero-leakage patient-level stratification.
3. Implement a **Leave-One-Hospital-Out (LOHO) cross-validation protocol** alongside independent in-domain evaluation.
4. Update the **Streamlit CAD Dashboard** to display hospital-stratified benchmarks, cross-site transfer gaps, and clinical operating points targeting $\ge 99\%$ accuracy on in-domain / multi-site cohorts while safeguarding against out-of-domain failure.

---

## 2. Directory Structure & File Organization

The target layout separates each acquisition site into its own independent directory while maintaining an optional root aggregate manifest:

```text
data/
└── processed_hospitals/
    ├── manifest.csv                            <-- Master composite manifest (all hospitals)
    ├── nih/                                    <-- NIH Clinical Center cohort (7,000 images)
    │   ├── train/
    │   │   ├── Normal/                         <-- Preprocessed 518x518 PNGs
    │   │   └── TB/
    │   ├── val/
    │   │   ├── Normal/
    │   │   └── TB/
    │   ├── test/
    │   │   ├── Normal/
    │   │   └── TB/
    │   └── manifest.csv                        <-- Hospital-specific manifest
    ├── shenzhen/                               <-- Shenzhen No. 3 People's Hospital (662 images)
    │   ├── train/{Normal,TB}/
    │   ├── val/{Normal,TB}/
    │   ├── test/{Normal,TB}/
    │   └── manifest.csv
    └── montgomery/                             <-- Montgomery County Chest Clinic (138 images)
        ├── train/{Normal,TB}/
        ├── val/{Normal,TB}/
        ├── test/{Normal,TB}/
        └── manifest.csv
```

### Path Resolution Guarantees:
- **Per-Hospital Relative Paths:** Within `data/processed_hospitals/{hospital}/manifest.csv`, `filename` is relative to that hospital's root: `test/TB/CHNCXR_0328_1.png`.
- **Master Manifest Relative Paths:** Within `data/processed_hospitals/manifest.csv`, `filename` includes the hospital directory prefix: `shenzhen/test/TB/CHNCXR_0328_1.png`.

---

## 3. Unified Manifest Schema Contract

Every `manifest.csv` (per-hospital and master) MUST strictly follow this column ordering, naming, and type specification:

| Field Name | Type | Allowed Values / Pattern | Description & Invariant |
| :--- | :--- | :--- | :--- |
| `filename` | `str` | Relative POSIX path | Path to preprocessed image relative to dataset root. Must exist on disk. |
| `label` | `str` | `TB`, `Normal` | Binary radiological class label. Exactly two classes allowed. |
| `split` | `str` | `train`, `val`, `test` | Patient-level partition split. No patient may appear in $>1$ split. |
| `patient_id` | `str` | Clean alphanumeric ID | Patient identifier extracted from filename (without view index or suffix). |
| `hospital` | `str` | `nih`, `shenzhen`, `montgomery` | Canonical hospital name. Lowercase, standardized. Replaces raw archive stems. |
| `patient_key` | `str` | `{hospital}:{patient_id}` | Globally unique namespaced identifier (e.g., `shenzhen:CHNCXR_0004`). |
| `source_archive` | `str` | Archive filename | Provenance origin archive (e.g., `shenzen.zip`, `nih.zip`, `mont_139.zip`). |
| `digest` | `str` | SHA-256 (64 hex chars) | Cryptographic hash of processed PNG file for bit-exact verification. |
| `target_size` | `str` | `518x518` | Standardized preprocessing spatial dimensions (height x width). |

### CSV Header Line:
```csv
filename,label,split,patient_id,hospital,patient_key,source_archive,digest,target_size
```

---

## 4. Patient ID Namespacing & Splitting Contract

### 4.1 Patient ID Extraction Rules
Extraction logic must be deterministic and prevent collisions across institutions:

1. **Montgomery County (`montgomery`):**
   - Source Pattern: `^MCUCXR_(?P<num>\d+)_[01]\.png$`
   - `patient_id`: `MCUCXR_####` (e.g., `MCUCXR_0001`)
   - `patient_key`: `montgomery:MCUCXR_0001`
   - Label mapping: `_1.png` $\to$ `TB`, `_0.png` $\to$ `Normal`
2. **Shenzhen (`shenzhen`):**
   - Source Pattern: `^CHNCXR_(?P<num>\d+)_[01]\.png$`
   - `patient_id`: `CHNCXR_####` (e.g., `CHNCXR_0004`)
   - `patient_key`: `shenzhen:CHNCXR_0004`
   - Label mapping: `_1.png` $\to$ `TB`, `_0.png` $\to$ `Normal`
3. **NIH Clinical Center (`nih`):**
   - Source Pattern: `^(?P<patient>\d{8})_(?P<view>\d{3})\.png$`
   - `patient_id`: `########` (First 8 digits, e.g., `00000001`)
   - `patient_key`: `nih:00000001`
   - Label mapping: `Normal` (or ground-truth pathology metadata)

### 4.2 Patient-Level Splitting Invariants (Zero Leakage)
For each hospital $H \in \{\text{nih}, \text{shenzhen}, \text{montgomery}\}$:
$$\text{Patients}(H_{\text{train}}) \cap \text{Patients}(H_{\text{val}}) = \emptyset$$
$$\text{Patients}(H_{\text{train}}) \cap \text{Patients}(H_{\text{test}}) = \emptyset$$
$$\text{Patients}(H_{\text{val}}) \cap \text{Patients}(H_{\text{test}}) = \emptyset$$

- **Deterministic Hash Assignment:** Splitting must use deterministic hashing:
  $$\text{hash\_val} = \text{SHA256}(\text{seed} + \text{patient\_key}) \pmod{10000} / 10000.0$$
- **Default Split Ratio:** $70\%$ train, $15\%$ val, $15\%$ test per hospital.
- **Stratification:** Patient grouping must be stratified by label (`TB` vs `Normal`) so that disease prevalence is preserved across train, validation, and test splits within each hospital.

---

## 5. Engineering Roles & Responsibilities

```mermaid
flowchart LR
    DE["Data Engineer (data-eng)"] -->|"processed_hospitals/{nih,shenzhen,montgomery} + manifest.csv"| MLE["ML Engineer (ml-eng)"]
    DE -->|"manifest schema & zero-leakage validator"| EVAL["Eval/XAI Specialist (eval-xai)"]
    MLE -->|"Checkpoints & Predictions per Hospital / LOHO"| EVAL
    EVAL -->|"Hospital Metrics JSON & Reports"| DASH["Streamlit CAD Dashboard"]
    MLE -->|"Model Ensembles"| DASH

    classDef role fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    class DE,MLE,EVAL,DASH role;
```

### 5.1 Data Engineering Contract (`data-eng`)
1. **Module Source of Truth:** Update `src/tb_detection_model/data/make_dataset.py` to support building hospital-specific directories:
   ```bash
   .venv/bin/tb-detection-model data build-hospitals \
     --raw-dir data/raw \
     --output-dir data/processed_hospitals \
     --seed 42 \
     --target-size 518 518
   ```
2. **Preprocessing Standardization:**
   - Spatial Dimensions: $518 \times 518$ uint8 grayscale PNG.
   - Central Thorax Anatomical ROI detection (`detect_thorax_roi`).
   - Aspect-preserving resize with zero-padding (`resize_with_padding`).
   - Contrast Limited Adaptive Histogram Equalization (`clahe_clip_limit=1.5`, `grid=(16, 16)`).
   - Bilateral noise filtering (`d=5`, $\sigma_{\text{color}}=30.0$, $\sigma_{\text{space}}=30.0$).
3. **Dataset Validation Contract:**
   Update `src/tb_detection_model/data/validate_processed.py`:
   - Validate every hospital subdirectory independently.
   - Assert zero patient overlap between train/val/test within each hospital.
   - Assert zero patient overlap between hospitals.
   - Assert 100% bidirectional correspondence between images on disk and manifest rows.

---

### 5.2 Machine Learning Engineering Contract (`ml-eng`)
1. **`TBDataset` Loader Contract:**
   Update `TBDataset` in `src/tb_detection_model/models/train_model.py`:
   ```python
   class TBDataset(Dataset):
       def __init__(
           self,
           root_dir: Path | str,
           split: str = "train",
           hospital: str | list[str] | None = None,  # Filter by hospital
           dual_representation: bool = True,
           target_size: tuple[int, int] = (518, 518),
           augment: bool = False,
       ): ...
   ```
   - Each batch item MUST include metadata:
     ```python
     return {
         "image": tensor,          # [C, H, W]
         "label": label_idx,       # 0 or 1
         "patient_id": patient_id, # str
         "hospital": hospital,     # 'nih', 'shenzhen', or 'montgomery'
         "filename": filename,     # str
     }
     ```
2. **Leave-One-Hospital-Out (LOHO) Training Protocol:**
   Implement LOHO orchestration in `train_model.py`:
   - **Fold 1 (`holdout_nih`):** Train on `shenzhen` + `montgomery`, Validate on `val` of same, Test on `nih/test`.
   - **Fold 2 (`holdout_shenzhen`):** Train on `nih` + `montgomery`, Validate on `val` of same, Test on `shenzhen/test`.
   - **Fold 3 (`holdout_montgomery`):** Train on `nih` + `shenzhen`, Validate on `val` of same, Test on `montgomery/test`.
3. **Model Naming & Checkpoint Storage:**
   - In-domain / Pooled models: `models/{model_name}_multisite/`
   - LOHO models: `models/{model_name}_loho_holdout_{hospital}/` (e.g., `models/dinov2_loho_holdout_shenzhen/best_model.pt`).

---

### 5.3 Evaluation & Explainability Contract (`eval-xai`)
1. **Disaggregated Evaluation Protocol:**
   Evaluation must NEVER solely report pooled numbers. For every model evaluated:
   - Compute independent metrics on `nih/test`, `shenzhen/test`, and `montgomery/test`.
   - Report: Accuracy, Sensitivity (Recall), Specificity, F1-Score, ROC-AUC, PR-AUC, Confusion Matrix ($TN, FP, FN, TP$).
2. **LOHO Generalization Gap Reporting:**
   For each hospital $H$, compute the Transfer Penalty:
   $$\Delta_{\text{Sens}} = \text{Sensitivity}_{\text{in-domain}}(H) - \text{Sensitivity}_{\text{LOHO}}(H)$$
   $$\Delta_{\text{Acc}} = \text{Accuracy}_{\text{in-domain}}(H) - \text{Accuracy}_{\text{LOHO}}(H)$$
3. **Standardized Metrics JSON Output Contract:**
   Per-hospital metrics must be written to:
   - `reports/{run_id}/metrics_{hospital}_{split}.json` (e.g., `metrics_shenzhen_test.json`)
   - `reports/loho/{model_name}/metrics_loho_holdout_{hospital}.json`
   Schema:
   ```json
   {
     "hospital": "shenzhen",
     "evaluation_type": "in_domain_test",
     "model_name": "SOTA_Ensemble",
     "split": "test",
     "sample_count": 99,
     "class_counts": {"Normal": 49, "TB": 50},
     "metrics": {
       "accuracy": 0.9899,
       "sensitivity": 1.0000,
       "specificity": 0.9796,
       "f1_score": 0.9901,
       "roc_auc": 0.9992,
       "pr_auc": 0.9991
     },
     "operating_points": {
       "who_tpp_triage": {"threshold": 0.52, "sensitivity": 1.000, "specificity": 0.9796},
       "sota_optimal": {"threshold": 0.59, "sensitivity": 1.000, "specificity": 0.9796}
     },
     "confusion_matrix": {"tn": 48, "fp": 1, "fn": 0, "tp": 50}
   }
   ```
4. **Explainability Attributions (Grad-CAM & Attention Saliency):**
   Ensure Grad-CAM heatmaps and attention token visualizations display hospital origin metadata on the overlay canvas to inspect whether model attention targets lung parenchyma or hospital-specific markers.

---

## 6. Streamlit CAD Dashboard Contract (`streamlit_app.py`)

The Streamlit CAD Dashboard must be upgraded to support hospital-specific performance analysis:

### 6.1 UI Navigation & Tabs
The dashboard MUST feature four primary tabs:
1. **Tab 1: Clinical Diagnostic Triage (Interactive Inference):**
   - Single-image upload or benchmark case selection.
   - Display predicted class, confidence, dual-representation channels, and Grad-CAM saliency.
   - **Hospital Domain Badge:** Display detected or user-specified hospital source (`NIH`, `Shenzhen`, `Montgomery`).
   - **Calibrated Threshold by Hospital:** Display operating threshold tuned for that specific hospital population.
2. **Tab 2: Hospital-Wise Performance Comparison:**
   - Multi-hospital comparison table breaking down SOTA Ensemble, DINOv2-Top4, ConvNeXt, and DenseNet across `NIH`, `Shenzhen`, and `Montgomery`.
   - Direct hospital-specific metrics pushing for $99\%+$ accuracy and specificity on in-domain cohorts:
     - Shenzhen Cohort: Target $\ge 99\%$ Sensitivity, $\ge 98\%$ Specificity.
     - Montgomery Cohort: Target $\ge 99\%$ Accuracy, $100\%$ Sensitivity.
     - NIH Cohort: Target $\ge 99.5\%$ Specificity.
3. **Tab 3: Leave-One-Hospital-Out (LOHO) Generalization Matrix:**
   - Transfer Heatmap: Train Hospital vs Test Hospital transfer performance.
   - Domain shift penalty metrics ($\Delta_{\text{Acc}}$, $\Delta_{\text{Sens}}$) showing generalization robustness.
4. **Tab 4: Architecture, Ethics & Clinical Disclaimer:**
   - WHO TPP compliance statement ($\ge 90\%$ triage sensitivity).
   - Research prototype disclaimer and CADt triage guidelines.

---

## 7. Migration & Backward Compatibility Guarantees

1. **Existing Processed Data Preserved:**
   - `data/processed/` and `data/processed_multisite/` remain intact and readable.
   - The new structure lives side-by-side in `data/processed_hospitals/`.
2. **CLI Backwards Compatibility:**
   - `tb-detection-model data build` continues to support existing `--output-dir` arguments.
   - Added command: `tb-detection-model data build-hospitals` for automated 3-site ingestion.
3. **Model Weights Compatibility:**
   - All previously trained checkpoints (`dinov2_multisite_top4`, `convnext_multisite`, etc.) remain fully functional and loadable.

---

## 8. Verification & Acceptance Criteria

| Checkpoint | Verification Method | Pass Criteria |
| :--- | :--- | :--- |
| **AC-01: Directory Creation** | `ls -la data/processed_hospitals/{nih,shenzhen,montgomery}` | All 3 hospital folders exist with `train`, `val`, `test` and `manifest.csv`. |
| **AC-02: Manifest Compliance** | Automated CSV header and schema check | All columns present, non-null, correct types, `patient_key` prefixed. |
| **AC-03: Zero Patient Leakage** | `tb-detection-model data validate --processed-dir data/processed_hospitals` | Zero patients cross train/val/test splits or hospital boundaries. |
| **AC-04: LOHO Metric Integrity** | Inspect `metrics_loho_holdout_*.json` | Independent JSON reports generated for each holdout site. |
| **AC-05: Streamlit Multi-Hospital UI** | `streamlit run streamlit_app.py --server.headless true` | App launches cleanly; displays hospital breakdown and LOHO matrix. |
| **AC-06: Regression Safety** | `.venv/bin/pytest -q` | 100% of test suite passes (0 regressions). |

---

*Architectural Contract Approved by Software Architect (`tb-architect`). Ready for execution across `data-eng`, `ml-eng`, and `eval-xai`.*
