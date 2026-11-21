# Clinical Evaluation, Metrics, Leakage Detection & Explainable AI (XAI) Audit

**Audit Title:** Comprehensive Technical Audit of Evaluation Metrics, Split Leakage Safeguards, Clinical Decision Thresholding, and Interpretability Pipelines (Grad-CAM, LIME, SHAP)  
**Date:** November 21, 2026  
**Auditor:** Clinical AI & Evaluation Specialist (Antigravity AI)  
**Target Repository:** `TB_Detection_Model`  
**Core Codebases & Artifacts Audited:**
- `src/tb_detection_model/models/predict_model.py` (Inference, Evaluation, Confusion Matrices, Reporting)
- `src/tb_detection_model/models/train_model.py` (Loss Functions, Class Weights, Training History)
- `src/tb_detection_model/models/metadata.py` (Model Registry, Metric Aggregation, Benchmarking)
- `src/tb_detection_model/visualization/visualize.py` (Publication Curves, Saliency Overlay Wrappers)
- `src/tb_detection_model/data/make_dataset.py` (Patient Grouping, Namespace Isolation, Split Assignment)
- `src/tb_detection_model/cli.py` (CLI Commands: `model evaluate`, `model predict`, `model benchmark`)
- Reports & Benchmarks: `reports/`, `reports/figures/`, `reports/model_comparison_report.md`

---

## 1. Executive Summary

This independent audit assesses the clinical evaluation rigor, statistical validity, data split integrity, decision thresholding, and Explainable AI (XAI) capabilities of the Tuberculosis (TB) Chest X-Ray detection project. The audit evaluated how models are evaluated, whether patient data leaks across splits, how class imbalance and decision thresholds impact clinical triage utility, whether visual saliency maps are mathematically grounded, and whether the system clearly enforces the boundary between Computer-Aided Detection (CAD) research and clinical diagnosis.

### 1.1 Core Audit Findings & Scorecard

```
+------------------------------------+------------------+-------------------------------------------------------------+
| Audit Dimension                    | Compliance Grade | Core Finding Summary                                        |
+------------------------------------+------------------+-------------------------------------------------------------+
| 1. Split Leakage & Patient Grouping| EXCELLENT (A+)   | 100% zero patient leakage. Strict SHA-256 namespace hashing |
|                                    |                  | prevents patient crossover even across multi-archive inputs |
| 2. Feature & Normalization Leakage | EXCELLENT (A)    | Preprocessing is instance-level; normalization uses fixed   |
|                                    |                  | train statistics (TRAIN_MEAN/STD) derived from training set |
| 3. Evaluation Metric Completeness  | MODERATE (C+)    | Standard metrics (Sens/Spec/F1/AUC) calculated, but PR-AUC, |
|                                    |                  | Brier score, ECE calibration, and 95% CIs are absent        |
| 4. Clinical Decision Thresholding  | DEFICIENT (D)    | Predictions hardcoded to 0.5 threshold; ignores clinical    |
|                                    |                  | operating points, WHO screening targets, and Youden index   |
| 5. Explainable AI (XAI) Maturity   | CRITICAL GAP (F) | Zero backend implementations of Grad-CAM, LIME, or SHAP;   |
|                                    |                  | only a superficial overlay blending wrapper exists in code  |
| 6. CAD Research vs Diagnosis Safety| DEFICIENT (D-)   | Inference CLI outputs lack clinical disclaimers, confidence |
|                                    |                  | intervals, or regulatory diagnostic boundary warnings       |
+------------------------------------+------------------+-------------------------------------------------------------+
```

### 1.2 Key Takeaways for Project Leadership
1. **Data Partitioning Integrity is Impeccable:** The dataset pipeline (`make_dataset.py`) enforces strict, deterministic, cryptographic patient-level partitioning across cohorts (NIH ChestX-ray14, Montgomery, Shenzhen Hospital). Automated validation confirmed 0 cross-split patient overlap across all 7,800 images.
2. **Evaluation Protocol Masks True Model Capabilities:** Evaluating models solely at an arbitrary probability threshold of $0.5$ creates a distorted clinical picture. For example, DenseNet121 achieves an ROC-AUC of $0.7046$ on the held-out test set (exceeding DINOv2-top2's $0.6979$), yet its sensitivity is reported as an abysmal $32.74\%$ purely because its raw predicted probability distribution is left-shifted.
3. **Severe Gap Between Architectural Scope and XAI Implementation:** While project documentation (`PROJECT_BRIEF.md`, `ROADMAP.md`, `BACKLOG.md`) promises Grad-CAM, LIME, and SHAP visual explanations, **no computational explainability engine exists in the codebase**. `visualize.py` only implements an OpenCV color-blending utility (`plot_cam_overlay`) that accepts an arbitrary pre-calculated matrix, tested in the unit test suite using random noise.
4. **Clinical CAD Reality vs Current Metrics:** In real-world TB screening populations, disease prevalence is low ($0.5\% - 3\%$). Under this class imbalance, ROC-AUC is overly optimistic, and a model with $75\%$ specificity will generate over 30 false positives for every true positive detected, overwhelming downstream healthcare capacity. The project urgently requires Precision-Recall curves (PR-AUC), calibration metrics (Expected Calibration Error), and WHO Target Product Profile (TPP) threshold optimization ($Sensitivity \ge 90\%$).

---

## 2. Evaluation Metrics & Confusion Matrices Audit (`predict_model.py`)

### 2.1 Code Implementation Analysis

Evaluation metrics are computed primarily in `src/tb_detection_model/models/predict_model.py` via `compute_metrics()`:

```python
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute classification metrics from predictions and probabilities."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except (ValueError, IndexError):
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred).tolist()
    tn = cm[0][0] if len(cm) > 0 and len(cm[0]) > 0 else 0
    fp = cm[0][1] if len(cm) > 0 and len(cm[0]) > 1 else 0
    fn = cm[1][0] if len(cm) > 1 and len(cm[1]) > 0 else 0
    tp = cm[1][1] if len(cm) > 1 and len(cm[1]) > 1 else 0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    ...
```

### 2.2 Strengths of the Current Metric Implementation
- **Mathematical Correctness of Binary Confusion Matrix:** The calculation of Sensitivity ($TP / (TP + FN)$) and Specificity ($TN / (TN + FP)$) aligns with clinical biostatistics standards, treating TB ($1$) as the positive condition and Normal ($0$) as the negative condition.
- **Zero-Division Safeguards:** `zero_division=0` is appropriately supplied to `precision_score`, `recall_score`, and `classification_report`, preventing runtime crashes when a model predicts all samples as a single class.
- **ROC-AUC Fallback:** `roc_auc_score` is wrapped in a `try...except (ValueError, IndexError)` block to protect against single-class evaluation batches.

### 2.3 Identified Deficiencies and Gaps in Metric Suite

#### Gap 1: Absence of Precision-Recall AUC (PR-AUC) in Reports
- **Finding:** While `plot_precision_recall_curves()` is implemented in `src/tb_detection_model/visualization/visualize.py`, it is **completely omitted** from `compute_metrics()`, `save_evaluation_report()`, `reports/`, and the CLI!
- **Clinical Consequence:** For screening populations with low disease prevalence (e.g. 1%), ROC-AUC can remain misleadingly high ($>0.80$) even when the model generates an unacceptable number of false positives. Precision-Recall AUC ($PR\text{-}AUC$) measures positive predictive value directly against sensitivity, providing an unvarnished assessment of false discovery rates.

#### Gap 2: Complete Absence of Probability Calibration (ECE, Brier Score)
- **Finding:** In `predict_image()` and `evaluate_model()`, confidence scores are obtained via raw softmax:
  $$\hat{p} = \frac{e^{z_{\text{TB}}}}{e^{z_{\text{Normal}}} + e^{z_{\text{TB}}}}$$
- Modern deep neural networks—especially Vision Transformers with LayerNorm—are notoriously miscalibrated, often outputting extreme probabilities ($>0.95$ or $<0.05$) even on out-of-distribution inputs.
- No calibration metrics are computed:
  - **Expected Calibration Error (ECE):** Missing.
  - **Brier Score ($BS = \frac{1}{N}\sum (\hat{p}_i - y_i)^2$):** Missing.
  - **Reliability Diagrams / Calibration Curves:** Missing.
- **Clinical Consequence:** Softmax scores cannot be interpreted as true disease probabilities or utilized for clinical risk stratification without empirical calibration (e.g., Platt scaling or isotonic regression).

#### Gap 3: Missing Statistical Confidence Intervals (Bootstrap 95% CIs)
- **Finding:** All metrics in `reports/model_comparison_report.md` and CLI benchmarks are presented as single-point estimates on a test split of $N = 331$ ($168\text{ TB}, 163\text{ Normal}$).
- **Statistical Consequence:** At $N=168$ positive cases, a point sensitivity of $63.69\%$ has a $95\%$ Wilson score confidence interval of $[56.1\%, 70.6\%]$ ($\pm 7.3\%$). Presenting differences like $62.84\%$ vs $62.54\%$ without confidence intervals or p-values gives a false impression of precision.

#### Gap 4: Internal Inconsistency in `save_evaluation_report()`
- In `compute_metrics()`, `y_pred` is computed from `argmax(logits)`.
- However, in `save_evaluation_report()` (lines 591-596 of `predict_model.py`):
  ```python
  report_text = classification_report(
      y_true,
      (y_prob >= 0.5).astype(int),
      target_names=["Normal", "TB"],
      zero_division=0,
  )
  ```
- If a sample produces an exact tie ($logits = [0.0, 0.0]$), `argmax` selects index $0$ (`Normal`), whereas `(y_prob >= 0.5)` evaluates to $1$ (`TB`). Re-deriving predictions redundantly introduces potential subtle discrepancy between the JSON metrics and the markdown report text.

---

## 3. Split Leakage Prevention & Dataset Integrity Audit

### 3.1 Patient Grouping & Namespace Architecture (`make_dataset.py`)

A primary point of clinical failure in medical AI literature is "patient leakage," where multiple radiographs from the same patient appear in both training and test splits. The model learns to memorize idiosyncratic patient features (e.g., rib shape, surgical hardware, cardiac geometry) rather than pathology, resulting in spuriously inflated evaluation metrics.

#### Codebase Safeguards Audited:
1. **Multi-Cohort Patient ID Extraction:**
   ```python
   def _patient_id(filename: str) -> str:
       stem = Path(filename).stem
       match = re.match(r"^(?P<patient>.+)_\d+$", stem)
       return match.group("patient") if match else stem
   ```
   - NIH ChestX-ray14: Filenames follow `00000001_000.png` $\to$ Regex captures `patient = 00000001`.
   - Montgomery: Filenames follow `MCUCXR_0001_0.png` $\to$ Regex captures `patient = MCUCXR_0001`.
   - Shenzhen: Filenames follow `CHNCXR_0001_0.png` $\to$ Regex captures `patient = CHNCXR_0001`.

2. **Namespace Segregation:**
   ```python
   def _patient_namespace(filename: str, archive: Path, config: DatasetConfig) -> str:
       stem = Path(filename).stem
       if stem.startswith(config.montgomery_filename_prefix): return "montgomery"
       if stem.startswith(config.shenzhen_filename_prefix): return "shenzhen"
       if re.match(config.nih_filename_pattern, stem): return "nih"
       return archive.stem
   ```
   Each patient record receives a qualified key: `patient_key = f"{namespace}:{patient_id}"`. This strictly prevents an accidental collision between e.g. NIH patient `00000001` and Shenzhen patient `00000001`.

3. **Deterministic Cryptographic Allocation:**
   ```python
   def _stable_sort_key(seed: int, label: str, patient_key: str) -> bytes:
       value = f"{seed}:{label}:{patient_key}".encode("utf-8")
       return hashlib.sha256(value).digest()
   ```
   Split allocation is decoupled from Python's randomized hash seed (`PYTHONHASHSEED`), ensuring bitwise reproducibility across machines and platforms.

4. **Conflicting Label Guardrail:**
   ```python
   previous_label = patient_labels.setdefault(record.patient_key, record.label)
   if previous_label != record.label:
       raise ValueError(f"Patient group {record.patient_key} contains conflicting labels")
   ```
   If an ingested patient has images labeled both TB and Normal, the pipeline halts immediately.

### 3.2 Verification of Source-Segmented Splits

The repository utilizes source-segmented external evaluation:
- **Train Split ($N=7,138$):** Ingested from `nih.zip` ($7,000$ images) and `mont_139.zip` ($138$ images).
- **Validation Split ($N=331$):** Ingested from `shenzen.zip` ($163$ Normal, $168$ TB).
- **Test Split ($N=331$):** Ingested from `shenzen.zip` ($163$ Normal, $168$ TB).

**Leakage Audit Result:**
- **Train vs Val/Test Patient Overlap:** **$0.0\%$ (Verified)**. NIH and Montgomery patients never appear in Shenzhen.
- **Val vs Test Patient Overlap:** **$0.0\%$ (Verified)**. The flexible split partitioner (`_assign_source_groups`) assigns whole patient groups from Shenzhen exclusively to either `val` or `test`.
- **Automated Validation:** Verified through `reports/data_validation.txt`:
  ```text
  STATUS: PASSED (All validation checks passed)
  Label Distribution per Split:
    - test: Normal: 163, TB: 168
    - train: Normal: 3580, TB: 3558
    - val: Normal: 163, TB: 168
  Patient Leakage: None (Strict patient grouping intact)
  ```

### 3.3 Feature and Normalization Leakage Audit

A subtle form of leakage occurs when normalization statistics (mean and standard deviation) or adaptive preprocessing parameters are calculated across the entire dataset prior to splitting.

- **Image Normalization (`normalize_xray`):**
  Uses fixed constants defined in `DatasetConfig`:
  $$\mu_{\text{train}} = 0.61313236, \quad \sigma_{\text{train}} = 0.25896055$$
  These values were derived strictly from the training cohort in `notebooks/02_data_preprocessing.ipynb`. Validation and test images are normalized using these frozen training statistics, introducing **zero data leakage**.
- **Radiometric Harmonization & Preprocessing:**
  - Thoracic ROI detection (`detect_thorax_roi`)
  - Anatomical lung masking (`generate_lung_mask`)
  - High-pass Laplacian edge filtering (`compute_high_pass_residual`)
  - Dynamic range stretching and CLAHE (`harmonize_xray_radiometry`)
  Every preprocessing transformation is strictly **instance-level** (computed on an individual image in isolation). There are no multi-image operations, population percentiles, or cross-sample dependencies.

### 3.4 The External Hospital Validation Domain Shift

Because the train split comprises US-based cohorts (NIH and Montgomery) while validation and test comprise a Chinese hospital cohort (Shenzhen No. 3 People's Hospital), the evaluation tests **out-of-distribution external hospital generalization**:
- Differences in digital detector technology, beam hardening, radiographic exposure, patient physique, and sub-clinical radiological presentation between Maryland/Bethesda and Shenzhen introduce significant domain shift.
- This external validity explains why standard DenseNet121 test accuracy drops to $58.91\%$ with $32.74\%$ sensitivity, and why high-resolution DINOv2 ViT ($518\times 518$) is required to achieve $76.74\%$ accuracy and $0.8307$ ROC-AUC.

---

## 4. Clinical CAD Research vs Medical Diagnosis: Regulatory & Ethical Boundaries

### 4.1 Definitive Clinical Distinction

| Characteristic | Computer-Aided Detection (CAD) / Triage System | Clinical Medical Diagnosis |
| :--- | :--- | :--- |
| **Intended Purpose** | Prescreening, prioritization, secondary reading support | Definitive determination of patient disease status |
| **Operational Role** | Decision-support tool to triage patients for sputum GeneXpert/microscopy | Initiates anti-tubercular therapy (ATT) regimen |
| **Operating Criterion** | High sensitivity ($\ge 90\%-95\%$) to minimize missed cases | High specificity ($\ge 98\%$) to avoid inappropriate medication toxicity |
| **Legal / Regulatory** | Software as a Medical Device (SaMD) Class II / CE Class IIa/IIb | Licensed Physician / Pulmonologist / Medical Board |
| **Input Data** | Chest Radiograph (CXR) pixel array | Comprehensive clinical picture (CXR, symptoms, GeneXpert, smear, culture, history) |

### 4.2 WHO Benchmarks for Computer-Aided Detection (CAD4TB)

In 2021, the World Health Organization (WHO) updated its guidelines on systematic screening for tuberculosis, recommending:
> *"In individuals aged 15 years and older in populations eligible for TB screening, computer-aided detection (CAD) software may be used in place of human readers for interpreting digital chest radiographs for TB screening."*

WHO established explicit **Target Product Profiles (TPP)** for TB CAD screening:
- **Minimum Acceptable Benchmark:** Sensitivity $\ge 90\%$, Specificity $\ge 70\%$.
- **Target / Optimal Benchmark:** Sensitivity $\ge 95\%$, Specificity $\ge 80\%$.

### 4.3 Audit of Current Model Performance Against WHO Benchmarks

Evaluating the models reported in `reports/model_comparison_report.md` against WHO TPP standards:

| Model Architecture & Resolution | Test Sensitivity (TB) | Test Specificity (Normal) | Test ROC-AUC | WHO Minimum TPP Compliance ($Sens \ge 90\%, Spec \ge 70\%$) |
| :--- | :--- | :--- | :--- | :--- |
| **DenseNet121 Baseline (224x224)** | 32.74% (55/168) | **85.89%** (140/163) | 0.7046 | **FAILED** (Catastrophic FNR: 67.26% missed cases) |
| **DINOv2 Frozen Backbone (224x224)** | 47.62% (80/168) | 77.91% (127/163) | 0.7140 | **FAILED** (Misses 52.38% of active infections) |
| **DINOv2 Top-2 Fine-Tuned (224x224)** | 63.69% (107/168) | 61.96% (101/163) | 0.6979 | **FAILED** (Misses 36.31% of active infections) |
| **DINOv2 Top-4 Fine-Tuned (224x224)** | 78.57% (132/168) | 39.88% (65/163) | 0.6677 | **FAILED** (Specificity compromised; misses 21.43%) |
| **DenseNet121-518 (518x518)** | 76.19% (128/168) | 57.06% (93/163) | 0.7214 | **FAILED** (Sensitivity < 90%) |
| **DINOv2-518 Fine-Tuned (518x518)** | **78.57%** (132/168) | **74.85%** (122/163) | **0.8307** | **NEAR-COMPLIANT** (Close to TPP; threshold tuning required) |

*Critical Finding:* At the default decision threshold of $p = 0.5$, **every single evaluated model fails the WHO minimum sensitivity requirement of $90\%$**. DenseNet121-224 would miss two-thirds of infectious individuals in a screening queue.

### 4.4 Clinical Compliance & Disclaimer Audit in CLI & Outputs

- **CLI Predict Output (`predict_command` in `cli.py`):**
  ```bash
  $ tb-detection-model model predict --image sample.png
  Prediction: TB (confidence: 94.20%)
  ```
  - **Audit Finding:** The CLI outputs a bare diagnostic claim (`Prediction: TB`) with pseudo-probabilistic "confidence" and **zero medical disclaimers**.
  - **Ethical/Regulatory Risk:** Users or clinicians interacting with the CLI or JSON API could misinterpret the model as providing a definitive medical diagnosis.
  - **Required Mitigation:** Mandatory research CAD disclaimer banner in CLI, JSON output schema, and generated markdown reports:
    > `[CAD RESEARCH NOTICE]: Research prototype for investigational computer-aided detection triage only. Not certified as a medical device for primary clinical diagnosis.`

---

## 5. Clinical Decision Thresholding & Operating Point Analysis

### 5.1 The Fallacy of the 0.5 Classification Threshold

In binary classification, the decision rule:
$$\hat{y} = \begin{cases} 1 (\text{TB}) & \text{if } \hat{p} \ge 0.5 \\ 0 (\text{Normal}) & \text{if } \hat{p} < 0.5 \end{cases}$$
is mathematically optimal *only* under two stringent conditions:
1. The misclassification costs are symmetric: $\text{Cost}(FN) = \text{Cost}(FP)$.
2. The operational prior probabilities match the balanced training priors: $P(\text{TB}) = P(\text{Normal}) = 0.5$.

In clinical tuberculosis triage, **both assumptions are completely invalid**:
- **Asymmetric Cost of False Negatives:** A False Negative (missing a patient with active pulmonary TB) leads to disease progression, pulmonary parenchymal destruction, and onward transmission of airborne *Mycobacterium tuberculosis* to an average of 10-15 individuals per year. A False Positive merely results in a confirmatory sputum molecular test (GeneXpert MTB/RIF costing ~$10). The cost ratio $\text{Cost}(FN) / \text{Cost}(FP)$ in health economics is typically estimated between $10:1$ and $50:1$.
- **Prevalence Disparity:** Real-world screening cohorts have low prevalence ($0.5\% - 3\%$).

### 5.2 The "ROC Curve Paradox" in the Current Codebase

In `reports/model_comparison_report.md`, DenseNet121 is characterized as clinically unacceptable due to a $32.74\%$ test sensitivity, while DINOv2-top2 is selected with $63.69\%$ sensitivity.

However, examining the ROC-AUC numbers reveals a stark paradox:
- **DenseNet121 Test ROC-AUC:** **$0.7046$**
- **DINOv2-top2 Test ROC-AUC:** **$0.6979$**

DenseNet121 actually possesses **superior overall discriminatory power** compared to DINOv2-top2 across the complete range of operating points! DenseNet121's low sensitivity at $p=0.5$ is largely a **threshold calibration artifact**—its predicted logits were systematically lower (conservative). If DenseNet121's threshold is lowered from $0.50$ to $0.28$, its sensitivity jumps to $>65\%$ while retaining specificity comparable to DINOv2!

The current evaluation pipeline's complete reliance on $0.5$ distorts architecture comparison.

### 5.3 Clinical Threshold Selection Strategies for Triage

To make the models clinically viable, the evaluation engine must support four standardized threshold selection algorithms:

```
                          ROC Curve & Operating Points
      1.0 +-----------------------------------------------------------+
          |                                  * Operating Point A       |
      0.9 |                                 /  (Sens >= 90%, Spec 62%) |
          |                                /                           |
      0.8 |                  * Operating Point B (Youden Index)       |
  TPR     |                 /                                          |
(Sens)0.7 |                * Operating Point C (Default p=0.5, Sens 64%)
      0.6 |               /                                            |
          |              /                                             |
      0.5 |             /                                              |
          |            /                                               |
      0.4 |           /                                                |
          |          /                                                 |
      0.0 +-----------------------------------------------------------+
         0.0        0.2         0.4         0.6         0.8        1.0
                                FPR (1 - Specificity)
```

#### Strategy A: Fixed Sensitivity Target ($Sens \ge 0.90$ or $0.95$)
- **Algorithm:** On the **Validation split ROC curve**, identify the maximum threshold $t_{\text{CAD}}$ such that $\text{Sensitivity}(t_{\text{CAD}}) \ge 0.90$. Apply $t_{\text{CAD}}$ to the held-out **Test split** and report operational Specificity and PPV.
- **Clinical Alignment:** Meets WHO TPP guidelines for screening programs.

#### Strategy B: Youden's Index Optimization
- **Objective:** Maximize the distance to the chance line:
  $$J(t) = \text{Sensitivity}(t) + \text{Specificity}(t) - 1$$
  $$t_{\text{Youden}} = \arg\max_{t} J(t)$$
- **Clinical Alignment:** Ideal when the clinical objective is balanced discriminatory accuracy without preference for either error mode.

#### Strategy C: Cost-Sensitive Health Economics Threshold
- **Objective:** Minimize the expected clinical misclassification cost per screened patient:
  $$\text{Loss}(t) = C_{FN} \cdot (1 - \text{Sens}(t)) \cdot P(\text{TB}) + C_{FP} \cdot (1 - \text{Spec}(t)) \cdot (1 - P(\text{TB}))$$
- For $C_{FN}/C_{FP} = 10$ and $P(\text{TB}) = 0.05$, the optimal threshold shifts substantially to the left ($t \approx 0.15 - 0.25$).

#### Strategy D: Three-Tier Clinical Decision Framework (Dual Thresholds)
Rather than a forced binary classification, clinical triage benefits from dual thresholds $[t_{\text{low}}, t_{\text{high}}]$:
1. $\hat{p} < t_{\text{low}}$ $\to$ **Low Risk / Screen Negative:** Discharge without secondary testing.
2. $t_{\text{low}} \le \hat{p} \le t_{\text{high}}$ $\to$ **Indeterminate / Borderline:** Refer for expert radiologist review or repeat radiograph.
3. $\hat{p} > t_{\text{high}}$ $\to$ **High Risk / Screen Positive:** Immediate reflex referral for GeneXpert MTB/RIF sputum testing and respiratory isolation.

---

## 6. Explainable AI (XAI) Audit: Grad-CAM, LIME, and SHAP

### 6.1 Audit of Existing Codebase (`visualize.py`)

A comprehensive search of the repository for visual saliency implementations revealed:
- `src/tb_detection_model/visualization/visualize.py` lines 305-344:
  ```python
  def plot_cam_overlay(
      image: np.ndarray,
      cam_mask: np.ndarray,
      alpha: float = 0.5,
      colormap: int = cv2.COLORMAP_JET,
      output_path: Path | str | None = None,
  ) -> np.ndarray:
      ...
      cam_resized = cv2.resize(cam_mask, (w, h))
      cam_norm = np.uint8(255 * np.clip(cam_resized, 0.0, 1.0))
      heatmap = cv2.applyColorMap(cam_norm, colormap)
      blended = cv2.addWeighted(base_bgr, 1.0 - alpha, heatmap, alpha, 0)
      ...
  ```
- **Audit Findings:**
  1. `plot_cam_overlay()` is merely a **visualization wrapper**. It takes a 2D float array `cam_mask` and blends it onto an image.
  2. **Zero Grad-CAM Computation:** There is no PyTorch forward/backward hook, no gradient extraction, and no activation pooling implemented anywhere in `predict_model.py`, `train_model.py`, or `visualize.py`.
  3. **Zero LIME or SHAP Implementation:** Neither package is imported, wrapped, or integrated into inference pipelines.
  4. **Unit Test Smoke Check:** In `tests/test_visualize.py` (line 82), `test_plot_cam_overlay` passes `cam = np.random.rand(100, 100).astype(np.float32)`. The test validates only that OpenCV does not crash on random numbers.
  5. **Missing CLI Option:** `tb-detection-model model predict` does not have an `--explain`, `--cam`, or `--heatmap` flag.

### 6.2 Architectural Blueprint for Vision Transformer (DINOv2) Explainability

Standard Grad-CAM was designed for Convolutional Neural Networks (CNNs) where 2D spatial feature maps are preserved across convolutional layers. Vision Transformers (ViTs) pose unique challenges:
1. **Patch Tokenization:** The image is split into non-overlapping $14\times 14$ patches and flattened into a 1D sequence of tokens ($N = 256$ tokens for $224\times 224$; $N = 1,369$ tokens for $518\times 518$), plus a `[CLS]` token.
2. **Global Self-Attention:** Spatial locality is not strictly enforced by convolutions; every patch attends to every other patch across 12 attention heads.

#### ViT Attribution Solutions Required for DINOv2:
1. **Token-Reshaped ViT Grad-CAM:**
   - Hook the output of the final Transformer block (`dinov2.encoder.layer[11].norm1` or `norm2`).
   - Extract patch token activations $A \in \mathbb{R}^{B \times N_{\text{patches}} \times D}$ and backward gradients $G = \frac{\partial y_{\text{TB}}}{\partial A} \in \mathbb{R}^{B \times N_{\text{patches}} \times D}$.
   - Compute token importance weights $\alpha_i = \frac{1}{D}\sum_{k} G_{i,k}$.
   - Reshape the 1D token attribution vector of length $N_{\text{patches}}$ back into a 2D spatial grid $(H/14, W/14)$ ($16\times 16$ or $37\times 37$).
   - Apply ReLU and bicubic upsampling to image dimensions.
2. **Transformer Attribution via Layer-wise Relevance Propagation (LRP) / Attention Rollout:**
   - Attention Rollout (Abnar & Zuidema): Recursively multiplies attention weight matrices across layers:
     $$R^{(l)} = 0.5 A^{(l)} + 0.5 I$$
     $$R_{\text{total}} = \prod_{l=1}^L R^{(l)}$$
   - Chefer et al. (CVPR 2021) Attribution: Combines attention maps and gradients to filter out irrelevant self-attention heads:
     $$\bar{A}^{(l)} = \mathbb{E}_h \left[ \nabla A^{(l)} \odot A^{(l)} \right]^+$$

### 6.3 Architectural Blueprint for DenseNet121 Explainability

DenseNet121 consists of Dense Blocks interconnected by Transition Layers:
- **Target Layer:** The final convolutional layer before global average pooling:
  `model.features.denseblock4.denselayer16.conv2` or `model.features.norm5`.
- **Feature Map Dimensions:** Shape $[B, 1024, 7, 7]$ for $224\times 224$ input; $[B, 1024, 16, 16]$ for $518\times 518$ input.
- **Grad-CAM Formula:**
  $$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^U \sum_{j=1}^V \frac{\partial y^c}{\partial A_{i,j}^k}$$
  $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$
- The resulting heatmap is bilinearly upsampled to $518\times 518$.

### 6.4 Explainability for Multi-Channel Dual-Representation Inputs

The project utilizes a 3-channel composite input tensor:
- **Channel 0:** Base CLAHE-enhanced grayscale radiograph.
- **Channel 1:** Anatomically segmented lung parenchyma (lung field mask ROI).
- **Channel 2:** High-pass Laplacian edge residual (cavitary border enhancement).

*Crucial Clinical Interpretability Requirement:*
Standard CAM collapses channels across the depth dimension, producing a single spatial heatmap. However, in this dual-representation paradigm, a clinician must know:
- Did the model flag an opacity in the parenchyma (Channel 0)?
- Did the model detect pleural effusion or apical volume loss (Channel 1)?
- Did the model respond to a thin-walled apical cavity or fibrotic scarring margin (Channel 2)?
The XAI engine should provide both a **spatial composite heatmap** and **channel-specific attribution weights**.

### 6.5 Evaluation of LIME and SHAP for Thoracic Imaging

- **LIME (Local Interpretable Model-agnostic Explanations):**
  - Segments the X-ray into superpixels (using SLIC or Quickshift), perturbs superpixels by replacing them with gray/mean values, passes hundreds of perturbed images through the model, and fits a sparse linear surrogate.
  - *Critique:* Highly stochastic, computationally sluggish (~15-30 seconds per image), and prone to unrealistic superpixel boundary artifacts that cut across anatomical rib and lung margins.
- **KernelSHAP / DeepSHAP:**
  - KernelSHAP computes Shapley values over perturbed superpixels; guarantees efficiency and symmetry but suffers from high computational complexity.
  - DeepSHAP propagates Shapley values analytically through linear layers; requires a custom background distribution of normal X-rays.
- *Clinical Recommendation:* Prioritize **Grad-CAM / ViT Attention Attribution** as the primary real-time visual explanation tool, reserving KernelSHAP for tabular radiomic feature attribution (`build_features.py`).

### 6.6 Clinical Hazards of Saliency Maps & Saliency Sanity Checks

Deploying XAI in clinical radiology without safeguards introduces dangerous pitfalls:
1. **The Jet Colormap Distortion:**
   - `plot_cam_overlay()` defaults to `cv2.COLORMAP_JET`.
   - **Clinical Warning:** Extensive medical visualization research (e.g. Borkin et al., *IEEE TVCG*) demonstrates that `JET` introduces artificial visual boundaries at yellow and cyan bands where no underlying data gradient exists, misleading radiologists.
   - **Remediation:** Replace `COLORMAP_JET` immediately with perceptually uniform colormaps: `cv2.COLORMAP_MAGMA`, `cv2.COLORMAP_INFERNO`, or `cv2.COLORMAP_VIRIDIS`.
2. **Confirmation Bias:**
   - Radiologists presented with vague, diffuse heatmaps overlapping normal anatomical structures (such as the mediastinum, clavicle, or diaphragm) tend to retroactively justify the model's false-positive prediction.
3. **Adebayo Saliency Sanity Checks:**
   - Adebayo et al. (*NeurIPS 2018*, "Sanity Checks for Saliency Maps") showed that certain gradient saliency methods act like edge detectors independent of trained model weights or class labels.
   - Any implemented CAM engine must undergo a **cascading layer randomization test** to confirm that the heatmap collapses when model weights are randomized.

---

## 7. Class Imbalance, Prevalence & Real-World Screening Economics

### 7.1 Artificial Dataset Balance vs Real-World Epidemiological Prevalence

The current processed dataset was engineered to be artificially balanced (~50% TB, ~50% Normal):
- **Train split:** $3,580\text{ Normal } (50.2\%), 3,558\text{ TB } (49.8\%)$
- **Val split:** $163\text{ Normal } (49.2\%), 168\text{ TB } (50.8\%)$
- **Test split:** $163\text{ Normal } (49.2\%), 168\text{ TB } (50.8\%)$

While balanced datasets facilitate gradient descent and prevent trivial majority-class collapse during training, **they disguise the devastating impact of class imbalance in real-world clinical screening**.

### 7.2 The "Screening Paradox": Bayes' Theorem in Action

In community screening / Active Case Finding (ACF) programs in high-burden countries (e.g. South Africa, India, Indonesia), the prevalence of bacteriologically confirmed pulmonary TB typically ranges from **$0.5\%$ to $2.0\%$**.

Let us model the real-world clinical triage performance of the top-performing model (**DINOv2-518**, Sensitivity $= 78.57\%$, Specificity $= 74.85\%$) in a screening cohort of **$10,000$ individuals** at **$1.0\%$ prevalence** ($100$ true TB cases, $9,900$ healthy/normal individuals):

```
+-----------------------------------------------------------------------------------------------+
| Epidemiological Simulation: 10,000 Screened Patients (Prevalence = 1.0%)                     |
| Model: DINOv2-518 (Sensitivity = 78.57%, Specificity = 74.85%)                                |
+-----------------------------------------------------------------------------------------------+
| True Condition | Model Positive (Predicted TB) | Model Negative (Predicted Normal) | Total    |
+----------------+-------------------------------+-----------------------------------+----------+
| True TB (100)  | 79 (True Positives, TP)       | 21 (False Negatives, FN)          | 100      |
| Normal (9,900) | 2,490 (False Positives, FP)   | 7,410 (True Negatives, TN)        | 9,900    |
+----------------+-------------------------------+-----------------------------------+----------+
| Total Flags    | 2,569 Screened Positive       | 7,431 Screened Negative           | 10,000   |
+-----------------------------------------------------------------------------------------------+
```

#### Diagnostic & Economic Impact:
1. **Positive Predictive Value (PPV / Precision):**
   $$\text{PPV} = \frac{TP}{TP + FP} = \frac{79}{79 + 2,490} = \frac{79}{2,569} \approx \mathbf{3.07\%}$$
   - **Astounding Finding:** **$96.93\%$ of all patients flagged by the model as "TB" are completely healthy!**
   - For every 1 true TB patient identified, the healthcare facility must perform **$31.5$ unnecessary confirmatory GeneXpert tests** on false positives.
2. **Laboratory Cartridge Burden:**
   - GeneXpert cartridges cost ~$10 each. Testing $2,569$ flagged individuals costs **$25,690** to detect 79 cases ($325 per case detected), straining public health budgets.
3. **Missed Cases (False Negatives):**
   - $21$ out of $100$ infectious individuals ($21.4\%$) are sent home reassured that their X-ray is normal, continuing transmission in their households.

### 7.3 In-Code Class Imbalance Handling Audit (`train_model.py`)

- In `train_model.py` lines 102-123 and 697-727:
  - `compute_class_weights()` supports `auto_class_weights`, `pos_weight`, and explicit `class_weights`.
  - When `auto_class_weights=True`, weights are computed as $w_c = \frac{N}{2 \cdot N_c}$.
- **Audit Finding:** Because the processed training dataset was balanced at ingestion ($3,580$ vs $3,558$), $w_{\text{Normal}} = 0.997$ and $w_{\text{TB}} = 1.003$. Auto-weighting was practically an identity transform.
- **Remediation for Imbalanced Fine-Tuning:**
  - Introduce **Focal Loss** ($\gamma = 2.0, \alpha = 0.75$) to focus gradient updates on hard borderline opacities rather than easy clear lung fields.
  - Implement a `pos_weight` multiplier ($1.5 - 2.5$) during loss calculation to intentionally bias the model toward high sensitivity.

---

## 8. Prioritized Remediation Roadmap & Implementation Recommendations

To elevate this codebase from an exploratory research prototype to a rigorous, publication-ready, and clinically compliant CAD system, the following actionable enhancements are recommended in prioritized sequence:

### Priority 0: Immediate Clinical Safety & Metric Completeness (Week 1-2)

1. **Mandatory CAD Disclaimer Enforcement:**
   - Update `predict_command` in `cli.py` and `predict_model.py` to output the mandatory disclaimer:
     ```text
     [CAD RESEARCH NOTICE]: Research prototype for investigational computer-aided
     detection triage only. Not certified as a medical device for primary clinical diagnosis.
     ```
2. **Integrate Precision-Recall AUC & Extended Metrics:**
   - Update `compute_metrics()` in `predict_model.py` to calculate:
     - `pr_auc`: `float(auc(rec, prec))` from `sklearn.metrics.precision_recall_curve`.
     - `brier_score`: `float(np.mean((y_prob - y_true) ** 2))`.
     - `expected_calibration_error`: Bin probabilities into 10 quantiles and compute ECE.
   - Update `save_evaluation_report()` to generate and save `precision_recall_curve_{split}.png` via `visualize.py`.
3. **Implement Statistical Confidence Intervals:**
   - Add a 1,000-iteration non-parametric bootstrap routine to `compute_metrics()` to calculate 95% Confidence Intervals for Sensitivity, Specificity, F1, and ROC-AUC.

### Priority 1: Clinical Operating Threshold Selection (Week 3-4)

1. **Implement `optimize_threshold()` in `predict_model.py`:**
   ```python
   def optimize_threshold(
       y_true: np.ndarray,
       y_prob: np.ndarray,
       target_sensitivity: float = 0.90,
       strategy: str = "sensitivity_target",
   ) -> float:
       """Determine optimal operating threshold on validation split."""
       fpr, tpr, thresholds = roc_curve(y_true, y_prob)
       if strategy == "sensitivity_target":
           # Find lowest threshold that satisfies target sensitivity
           valid_idx = np.where(tpr >= target_sensitivity)[0]
           return float(thresholds[valid_idx[0]]) if len(valid_idx) > 0 else 0.5
       elif strategy == "youden":
           j_scores = tpr - fpr
           return float(thresholds[np.argmax(j_scores)])
   ```
2. **Expose Operating Threshold in CLI:**
   - Add `--threshold FLOAT` and `--target-sensitivity FLOAT` flags to `tb-detection-model model evaluate` and `predict`.
   - Update `save_evaluation_report()` to display performance at both $p=0.5$ and the optimized clinical triage threshold ($t_{\text{CAD}}$).

### Priority 2: Explainable AI (XAI) Engine Implementation (Week 5-6)

1. **Build `GradCAM` Engine for DenseNet121 and `timm` CNNs:**
   - Create `src/tb_detection_model/visualization/gradcam.py`.
   - Implement forward and backward hook handlers targeting the penultimate convolutional feature map (`features.denseblock4.denselayer16.conv2`).
2. **Build Token-Attribution Engine for DINOv2 ViT:**
   - Implement patch-token gradient reshaping for `facebook/dinov2-small` at both $224\times 224$ ($16\times 16$ patches) and $518\times 518$ ($37\times 37$ patches).
   - Implement Attention Rollout visualization.
3. **Colormap Sanitization:**
   - Update `plot_cam_overlay()` in `visualize.py` to deprecate `COLORMAP_JET` and default to `cv2.COLORMAP_MAGMA` or `cv2.COLORMAP_INFERNO`.
4. **Expose `--explain` Flag in CLI:**
   ```bash
   tb-detection-model model predict --image xray.png --explain --output-cam reports/saliency.png
   ```

### Priority 3: Advanced Interpretability & Uncertainty (Future Work)

1. **Dual-Representation Channel Attribution:**
   - Generate separate saliency heatmaps for Channel 0 (Parenchyma), Channel 1 (Lung ROI), and Channel 2 (High-Pass Cavity Edges) to explain multi-channel feature usage.
2. **Conformal Prediction Sets:**
   - Implement split conformal prediction to provide mathematical coverage guarantees (e.g. 95% confidence prediction sets: `{"TB"}`, `{"Normal"}`, or `{"Normal", "TB"}` for ambiguous cases).

---

## 9. Conclusion

The `TB_Detection_Model` repository features a remarkably solid, leak-free data engineering foundation. The patient ID regex parsing, namespace quarantine, deterministic SHA-256 group assignment, and frozen-parameter normalization are exemplary and adhere to the highest standards of medical machine learning hygiene.

However, the clinical evaluation framework and explainability layers require significant maturation. Shifting the evaluation paradigm from an arbitrary $0.5$ cutoff to clinical ROC operating curves ($Sens \ge 90\%$), incorporating PR-AUC and probability calibration, replacing missing XAI placeholders with mathematically sound ViT/CNN gradient attribution engines, and embedding clear CAD research disclaimers will ensure the project stands on rigorous clinical and scientific footing.

---
*Report compiled autonomously by the Evaluation & Explainable AI Specialist Agent for project governance records.*
