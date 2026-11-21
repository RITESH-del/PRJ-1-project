# Project Architecture: TB Detection Model

## 1. Executive Overview

The **TB Detection Model** project is an end-to-end deep learning and radiomics system designed for tuberculosis (TB) detection from frontal chest X-ray radiographs (CXRs). The project ingests raw dataset ZIP archives (e.g., Shenzhen, Montgomery County, NIH, Kaggle), groups images strictly by patient to prevent data leakage, applies domain-specific radiomic preprocessing (lung ROI segmentation, bilateral symmetry analysis, CLAHE, and high-pass residual filtering), and trains state-of-the-art vision foundation models (Vision Transformer DINOv2, DenseNet-121, and any `timm` vision backbone) with clinical evaluation reporting.

```text
[Raw CXR ZIP Archives] 
          │
          ▼  (tb-detection-model data build)
[Deterministic Patient-Stratified Preprocessing]
   ├── Grayscale conversion & central lung ROI extraction
   ├── CLAHE enhancement & bilateral lung symmetry
   └── High-pass residual & multi-channel dual representation
          │
          ▼
[data/processed/{train,val,test}/{TB,Normal} + manifest.csv]
          │
          ├──► [tb-detection-model data validate] (Header & split leakage audit)
          ├──► [src/tb_detection_model/features]  (Statistical & GLCM radiomics)
          │
          ▼  (tb-detection-model model train)
[Deep Learning Backbones: DINOv2 / DenseNet / timm]
   ├── Dual-representation inputs (518x518 / 224x224)
   ├── Differential LR for top-k Transformer blocks
   └── Early stopping & class imbalance weighting
          │
          ▼  (tb-detection-model model evaluate / predict)
[Clinical Evaluation & Inference Reports]
   ├── Accuracy, Sensitivity (Recall), Specificity, ROC-AUC, PR-AUC
   ├── Confusion matrix & ROC/PR curve plots (reports/figures/)
   └── Hugging Face Hub pulling and remote model inspection
```

---

## 2. Repository Layout

```text
.
├── tb-detection.toml          # Canonical declarative configuration
├── pyproject.toml             # uv package definition and CLI entry points
├── Makefile                   # Developer shortcuts (sync, test, lint, data)
├── data/
│   ├── raw/                   # Immutable raw ZIP archives (e.g., shenzen.zip)
│   ├── interim/               # Extracted / exploratory interim samples
│   └── processed/             # Canonical preprocessed PNGs and manifest.csv
│       ├── train/{TB,Normal}/
│       ├── val/{TB,Normal}/
│       ├── test/{TB,Normal}/
│       └── manifest.csv
├── models/                    # Trained model checkpoints (*.pt, *.safetensors)
│   ├── densenet121/
│   ├── densenet121_518/
│   ├── dinov2/
│   ├── dinov2_518/
│   ├── dinov2_frozen/
│   ├── dinov2_top2/
│   └── dinov2_top4/
├── reports/                   # Clinical evaluation markdown reports & metrics
│   └── figures/               # ROC curves, confusion matrices, distributions
├── notebooks/                 # Exploratory data analysis and model training logs
├── src/
│   ├── data/                  # Legacy script compatibility wrappers
│   ├── features/              # Feature engineering compatibility wrapper
│   ├── models/                # Model training/prediction compatibility wrappers
│   ├── visualization/         # Visualization compatibility wrapper
│   └── tb_detection_model/    # Core package implementation
│       ├── cli.py             # Typer CLI application hierarchy
│       ├── config.py          # Typed TOML configuration and precedence parser
│       ├── repl.py            # Prompt-toolkit interactive REPL shell
│       ├── status.py          # Diagnostics and hardware/dataset health check
│       ├── wizard.py          # Guided step-by-step workflow wizard
│       ├── data/
│       │   ├── make_dataset.py       # Raw-to-PNG pipeline & preprocessing
│       │   ├── validate_processed.py # Manifest, header, & patient-leakage audit
│       │   ├── extract.py            # Archive extraction utility
│       │   └── create_interim.py     # Interim data sampler
│       ├── features/
│       │   └── build_features.py     # Statistical, GLCM, symmetry radiomics
│       ├── models/
│       │   ├── train_model.py        # PyTorch / DINOv2 / DenseNet training loop
│       │   ├── predict_model.py      # Inference, batch evaluation, metrics
│       │   └── metadata.py           # Checkpoint inspection and benchmarks
│       └── visualization/
│           └── visualize.py          # Publication-quality ROC, PR, and CAM plots
└── tests/                     # Comprehensive pytest test suite (100+ tests)
```

---

## 3. Data Pipeline & Radiomic Preprocessing

### 3.1 Raw to Processed Data Build
The canonical dataset generator (`tb-detection-model data build`) reads raw ZIP archives from `data/raw/` and produces deterministic, patient-grouped splits:
1. **Archive Ingestion & Deduplication:** Validates archive headers and hashes image payloads to eliminate duplicates.
2. **Patient Identifier Extraction:** Parses filenames and labels to group all images from the same patient together.
3. **Stratified Split Assignment:** Assigns patient groups to `train` (70%), `val` (15%), and `test` (15%) while maintaining class balance between TB and Normal.
4. **Radiomic Preprocessing:**
   - Grayscale conversion and intensity clipping.
   - Lung field ROI extraction (bounding box based on intensity thresholding).
   - Aspect-ratio preserving resize and padding to target dimension (e.g., 224x224 or 518x518).
   - Median blurring for sensor noise suppression.
   - Contrast Limited Adaptive Histogram Equalization (CLAHE).
   - High-pass residual extraction and optional lung segmentation mask generation.
5. **Output Structure:** Writes standard 8-bit grayscale PNGs into `data/processed/{split}/{label}/*.png` and exports `data/processed/manifest.csv`.

### 3.2 Dataset Validation
The validation module (`src/tb_detection_model/data/validate_processed.py`, accessible via `tb-detection-model data validate`) enforces strict dataset guarantees:
- Every image has a valid PNG magic header (`\x89PNG\r\n\x1a\n`) and non-zero size.
- 100% bidirectional consistency between manifest rows and disk files.
- **Zero patient leakage:** Ensures no `patient_id` appears across multiple splits.
- Split label integrity (`TB` and `Normal`).

---

## 4. Feature Extraction & Radiomics

The feature engineering module (`src/tb_detection_model/features/build_features.py`) extracts quantitative radiomic features from chest X-rays for baseline machine learning models or clinical biomarkers:
- **First-Order Intensity Moments:** Mean, standard deviation, skewness, kurtosis, median, energy, and Shannon entropy.
- **GLCM Texture Descriptors:** Gray-Level Co-occurrence Matrix properties including contrast, dissimilarity, homogeneity, energy (angular second moment), and correlation.
- **Bilateral Lung Symmetry:** Quantifies left-right lung opacity disparity and Pearson correlation, capturing unilateral consolidations and cavitary lesions characteristic of tuberculosis.
- **Gradient & Edge Density:** Computes Sobel horizontal/vertical gradients and Laplacian edge energies in parenchymal fields.

---

## 5. Model Architecture & Training Pipeline

### 5.1 Model Families
The modeling framework (`src/tb_detection_model/models/train_model.py`) supports:
1. **DINOv2 (Vision Transformer):** Uses self-supervised ViT representations (`facebook/dinov2-small`, `dinov2-base`, etc.) capable of capturing fine-grained radiographic opacities.
2. **DenseNet-121:** Established clinical benchmark featuring dense feature reuse, effective for radiological image classification.
3. **`timm` Vision Backbones:** Flexible support for standard architectures (e.g., `resnet18`, `convnext_tiny`, `efficientnet`).

### 5.2 Multi-Channel Dual Representation
Chest X-rays can be fed as a 3-channel composite tensor:
- **Channel 0:** CLAHE-enhanced radiograph.
- **Channel 1:** High-pass residual highlighting apical cavitations and infiltrates.
- **Channel 2:** Segmented lung field mask focusing attention on lung parenchyma.

### 5.3 Training Techniques
- **Differential Learning Rates:** Fine-tunes the classification head at a primary learning rate (e.g., $10^{-3}$) while updating top-$k$ Transformer blocks at a reduced backbone rate (e.g., $5 \times 10^{-5}$).
- **Early Stopping:** Monitors validation loss with configurable patience and delta.
- **Class Imbalance Mitigation:** Dynamic class weights and positive-class weighting (`--pos-weight`) to optimize sensitivity.
- **Checkpointing:** Automatically tracks and saves `best_model.pt` and `final_model.pt`.

---

## 6. Evaluation, Inference & Hugging Face Integration

The evaluation module (`src/tb_detection_model/models/predict_model.py`) computes:
- Standard metrics: Accuracy, Precision, Recall (Sensitivity), Specificity, F1-score, ROC-AUC, and PR-AUC.
- Clinical confusion matrices and Markdown summary reports saved in `reports/`.
- Hugging Face Hub support:
  - Inference directly from remote HF Hub repositories (`--hf-model`).
  - Pulling models to local disk (`tb-detection-model model pull`).
  - Remote and local model inspection (`tb-detection-model model info`).

---

## 7. Interactive Interfaces & CLI Architecture

Built with Typer and prompt-toolkit, the command hierarchy provides:
- **CLI Commands:** `data {build, validate, extract, interim}`, `model {train, evaluate, predict, pull, list, info, benchmark}`, and `config {init, show, validate}`.
- **Interactive REPL:** `tb-detection-model repl` with tab autocompletion and shortcuts (`train`, `build`, `eval`, `status`).
- **Guided Wizard:** `tb-detection-model wizard` providing step-by-step guidance for data building and model training.
- **System Doctor:** `tb-detection-model status` checking Python, PyTorch, CUDA, dataset row counts, and checkpoint inventories.
