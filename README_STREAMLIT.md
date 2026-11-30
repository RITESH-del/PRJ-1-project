# Tuberculosis Detection CAD Dashboard (Streamlit)

A browser dashboard for classifying chest X-rays as **Normal** or **TB** using state-of-the-art vision models and heterogeneous ensembling developed in this project.

> [!NOTE]
> **RESEARCH PROTOTYPE ONLY - NOT FOR INDEPENDENT CLINICAL DIAGNOSIS**  
> This software is designed for medical imaging research and computer-aided triage (CADt) experimentation in compliance with WHO CAD guidance. It does not replace board-certified radiological review, sputum smear microscopy, or confirmatory molecular diagnostics.

---

## Key Features

1. **✨ SOTA Heterogeneous Multi-Architecture Ensemble:**
   - Combines Vision Transformers (`DINOv2-Small Top-4`, `DINOv2-Base`) with modern ConvNets (`ConvNeXt-Tiny`, `DenseNet-121`).
   - Achieves **98.89% Accuracy**, **99.49% Specificity**, **98.29% Sensitivity**, and **0.99867 ROC-AUC** with only 13 total errors out of 1,170 test cases.
2. **Clinical Decision Presets (WHO Target Product Profile):**
   - **🎯 SOTA Optimal ($\tau = 0.59$):** 98.89% Accuracy, 99.49% Specificity (only 3 false alarms in 586 cases).
   - **🔬 WHO TPP Community Triage ($\tau = 0.52$):** 98.46% Sensitivity (detects >98% of active tuberculosis infections).
   - **⚖️ Balanced Operating Point ($\tau = 0.55$):** 98.63% Accuracy, 98.81% Specificity.
   - **🛠️ Custom Slider:** Granular threshold adjustment across $[0.05, 0.95]$.
3. **Dual-Representation & Radiomic Channel Viewer:**
   - Synchronized 3-channel radiomic visualization:
     - Channel 0: Grayscale CLAHE-enhanced radiograph
     - Channel 1: Isolated pulmonary parenchyma
     - Channel 2: High-pass residual edge map
4. **Quick Demo Gallery:**
   - One-click testing with preloaded verified benchmark cases (Normal, Confirmed TB, and Apical Cavitary lesions) without requiring local image uploads.
5. **Interactive Benchmark Leaderboard:**
   - Dedicated tab comparing all trained models, ROC-AUC, sensitivity, specificity, and error breakdowns on the held-out multi-site test split.

---

## Launch

Run from the repository root with the active `.venv`:

```bash
.venv/bin/streamlit run streamlit_app.py
```

Streamlit will print the local server URL (typically `http://localhost:8501`). On remote DGX/cluster nodes, forward the port via SSH:

```bash
ssh -L 8501:localhost:8501 dgx-s-bmu-soet-240609
```
Then navigate to `http://localhost:8501` in your browser.

---

## Architecture & Code Integration

The dashboard directly leverages existing production modules:

| Step | Function / Module Used |
| :--- | :--- |
| **Preprocessing & Segmentation** | `preprocess_xray`, `generate_lung_mask`, `compute_high_pass_residual`, `normalize_xray` in `src/tb_detection_model/data/make_dataset.py` |
| **Model Loading** | `_load_from_directory` in `src/tb_detection_model/models/predict_model.py` |
| **Inference Pipeline** | Dual-view Test-Time Augmentation (TTA) with calibrated weighted fusion |
