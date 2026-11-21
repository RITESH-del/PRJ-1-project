# Project Brief: TB Detection Model Refactoring

## 1. Project Objectives & Vision
The **TB Detection Model** project is an end-to-end deep learning, radiomics, and clinical evaluation system designed for computer-aided detection (CAD) of pulmonary tuberculosis (TB) from frontal chest X-ray radiographs (CXRs).

The core mission is to establish a modular, robust, reproducible, and verifiable codebase that handles raw dataset ingestion with zero patient leakage, applies state-of-the-art domain-specific radiomic preprocessing, trains and fine-tunes deep vision foundation models (Vision Transformer DINOv2, DenseNet-121, `timm` backbones), generates explainable AI visualizations (Grad-CAM, SHAP), and produces rigorous clinical validation reports.

## 2. Client & Product Owner Relationship
- **Client & Product Owner:** Human user.
- **Single Point of Contact:** Chief Orchestrator & Technical Project Manager.
- **Accountability:** The Orchestrator manages the specialist engineering team, verifies all outcomes, maintains project records, and reports consolidated results to the client.
- **Operating Rule:** No direct coordination required by the client. Client approval is strictly required before any major architectural, dataset, or destructive changes.

## 3. Scope of Work
- **Discovery & Auditing:** Comprehensive audit of architecture, data ingestion, radiomics, modeling pipelines, evaluation protocols, test coverage, and documentation.
- **Architecture Refactoring:** Unify package namespace under `src/tb_detection_model/`, retire or modernize deprecated legacy wrappers (`src/data/`, `src/features/`, `src/models/`, `src/visualization/`), ensure strict configuration precedence and typed contracts.
- **Data Integrity & Validation:** Preserve deterministic patient-stratified splitting, immutable raw storage (`data/raw/`), non-destructive 8-bit grayscale PNG preprocessing, and automated bidirectional manifest audits.
- **Deep Learning & Radiomics:** Support DINOv2 ViT, DenseNet-121, multi-channel composite tensors (CLAHE + High-Pass Residual + Lung Field Mask), differential learning rates, and reproducible training loops.
- **Evaluation & Explainable AI (XAI):** Clinical metrics (Sensitivity/Recall, Specificity, ROC-AUC, PR-AUC, F1), clinical operating threshold selection, Grad-CAM/SHAP interpretability, and publication-ready diagnostic reporting.
- **Testing & Quality Assurance:** 100% passing pytest regression suite, flake8 PEP 8 compliance, CI/CD readiness.
- **Documentation & DX:** Accurate, synchronized documentation across `README.md`, `AGENTS.md`, `architecture.md`, Sphinx docs, and CLI `--help`.

## 4. Key Constraints & Non-Negotiables
1. **Medical Context:** Never claim clinical validity or medical diagnosis without evidence. Maintain strictly clinical research terminology.
2. **Patient Separation:** Zero data leakage across splits. Patient IDs must be strictly partitioned.
3. **Immutability of Raw Data:** `data/raw/` is read-only. Generated processed data must never be committed to git.
4. **Environment & Tooling:** Python-first, managed exclusively via `uv` and the project `.venv`.
5. **Class Conventions:** Preserve exact directory and label names: `TB` and `Normal`.
