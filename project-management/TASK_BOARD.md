# Project Task Board

## Active Team Roster (Herdr Workspace `w19`)

| Role | Agent Name | Pane ID | Focus Area |
| :--- | :--- | :--- | :--- |
| **Chief Orchestrator** | `tb-orchestrator` | `w19:p1` | Team coordination, task assignment, quality gates |
| **Systems Architect** | `tb-architect` | `w19:p3` | Software architecture, ADRs, module interfaces |
| **Data Pipeline Engineer** | `tb-data-eng` | `w19:p4` | Hospital splits, manifest hygiene, DICOM handlers |
| **Deep Learning Engineer** | `tb-ml-eng` | `w19:p5` | Model architectures, GPU training, checkpointing |
| **Evaluation & XAI Specialist** | `tb-eval-xai` | `w19:p6` | Model evaluation, Grad-CAM, WHO triage operating points |
| **QA Engineer** | `tb-qa-eng` | `w19:p7` | Pytest coverage, PEP 8 compliance, CI/CD safety |
| **Documentation Engineer** | `tb-doc-eng` | `w19:p8` | Technical documentation, user guides, compliance sync |
| **Medical Imaging Researcher** | `tb-researcher` | `w19:p9` | Shortcut analysis, clinical literature, domain shifts |
| **Clinical & Regulatory Lead** | `tb-clinical-lead` | `w19:pA` | FDA SaMD dossier, clinical risk mitigation, WHO TPP |
| **Independent LLM Judge** | `tb-judge` | `w19:pB` | Autonomous audit, 8-dimension rubric, veto enforcement |
| **Domain Adaptation Specialist** | `tb-domain-adapt` | `w19:pC` | Invariant representation learning, DANN, Fourier adaptation |
| **Anatomical Segmentation Lead** | `tb-seg-specialist` | `w19:pD` | Deep lung segmentation, apical preservation, edge masks |
| **Clinical Biostatistician** | `tb-biostat` | `w19:pE` | DeLong 95% CIs, Wilson score intervals, leakage-free calibration |

## Active Sprint: Generalization Engineering & LLM Judge Veto Remediation

| Task ID | Task Description | Owner | Priority | Dependencies | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GEN-01** | Retract False SOTA Claims & Re-align Baselines to Unseen Cohorts | Chief Orchestrator / Documentation Engineer | High | LLM Judge Audit (DIR-DOC-01) | **DONE** |
| **GEN-02** | Purge Hardcoded Benchmark Constants from evaluate_hospitals.py | Evaluation Specialist | High | DIR-EVAL-01 | **DONE** |
| **GEN-03** | Deep Anatomical Lung Segmentation Pipeline (Prevent Apical Cavity Clipping) | Segmentation Lead | High | DIR-DAT-02 | **DONE** |
| **GEN-04** | Fourier Domain Adaptation (FDA) & Domain-Adversarial (DANN) Feature Learning | Domain Adaptation Lead | High | DIR-MOD-01 | **DONE** |
| **GEN-05** | DeLong 95% Confidence Intervals & Strict Test-Split Locking | Clinical Biostatistician | High | DIR-EVAL-02..03 | **DONE** |
| **GEN-06** | Full 3-Fold LOHO Checkpoint Retraining on Kubernetes GPU | Deep Learning Engineer | High | GEN-03, GEN-04 | **DONE** |
| **GEN-07** | LLM Judge Re-Audit & Certification Gate Verification (Iteration 3) | Independent LLM Judge | High | GEN-01..06 | **IN_PROGRESS** |

## Clinical Deployment & Regulatory Governance Tasks (Phase 6)

| Task ID | Task Description | Owner | Priority | Dependencies | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CLIN-01** | DICOM/PACS Ingestion Pipeline & Photometric MONOCHROME1/2 Inversion | Software Architect | High | None | **READY** |
| **CLIN-02** | Pre-Inference Image Quality Assessment (IQA) & Non-Chest View Rejection | Data Engineer | High | None | **READY** |
| **CLIN-03** | Calibrated WHO TPP Triage Operating Point (Sensitivity >= 90%) | Clinical Lead | High | DECONF-05 | **READY** |
| **CLIN-04** | Radiologist Second-Reader Workflow with Interactive Grad-CAM Review | Evaluation & XAI Specialist | High | DECONF-06 | **READY** |
| **CLIN-05** | Tamper-Evident Audit Logging for GMLP & FDA SaMD Compliance | Software Architect | Medium | None | **READY** |

## Core Engineering & Refactoring Tasks

| Task ID | Task Description | Owner | Priority | Dependencies | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **REF-01** | Package Layout Unification & Deprecation of Shims | Software Architect | High | Client Approval | **READY** |
| **REF-02** | CLI Lazy Loading to Eliminate 9s Cold-Start Latency | Software Architect | High | Client Approval | **READY** |
| **REF-03** | Decouple Config & Add Complete [model] Schema Validation | Software Architect | Medium | Client Approval | **READY** |
| **REF-04** | Update pyproject.toml Dependencies (rich, prompt-toolkit) | Software Architect | High | Client Approval | **READY** |
| **DAT-01** | Pass Lung Field Masks into Feature Table Extraction | Data Engineer | High | DECONF-03 | **READY** |
| **DAT-03** | Resolve Raw Archive Duplication in data/raw/ Catalog | Data Engineer | Medium | Client Approval | **READY** |
| **MOD-01** | DataLoader Determinism & PyTorch CUDA Reproducibility Flags | ML Engineer | Medium | Client Approval | **READY** |
| **MOD-02** | Eliminate Duplicate Parameter Keys in DenseNet State-Dict | ML Engineer | Medium | Client Approval | **READY** |
| **MOD-03** | Dynamic Model Target Resolution from Checkpoint Metadata | ML Engineer | Medium | Client Approval | **READY** |
| **MOD-04** | Add K8s MIG Pod Cleanup Traps & TTL Management | ML Engineer | Low | Client Approval | **READY** |
| **XAI-02** | Implement PyTorch Native Grad-CAM & Attention Saliency | Evaluation & XAI Specialist | High | Client Approval | **READY** |
| **XAI-03** | Add PR-AUC, ECE Calibration & 95% Confidence Intervals | Evaluation & XAI Specialist | High | Client Approval | **READY** |
| **XAI-04** | Enforce CAD Research Disclaimers & Safety Boundaries | Evaluation & XAI Specialist | High | Client Approval | **READY** |
| **QA-01** | Add pytest Markers (@pytest.mark.slow) for Neural Nets | QA Engineer | Medium | Client Approval | **READY** |
| **QA-02** | Add End-to-End CLI Integration Tests (model evaluate, etc.) | QA Engineer | High | Client Approval | **READY** |
| **QA-03** | Modernize test_environment.py (Python >= 3.12 Check) | QA Engineer | Low | Client Approval | **READY** |
| **DOC-01** | Rewrite README.md Reflecting Modern Production System | Documentation Engineer | High | Client Approval | **READY** |
| **DOC-02** | Resolve Contradictions in AGENTS.md and CONTRIBUTING.md | Documentation Engineer | High | Client Approval | **READY** |
| **DOC-03** | Fix Sphinx Documentation Scaffold (docs/) | Documentation Engineer | Medium | Client Approval | **READY** |

## Completed Tasks

| Task ID | Task Description | Owner | Priority | Dependencies | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AUD-01** | Software Architecture & Module Hierarchy Audit | Software Architect | High | None | **DONE** |
| **AUD-02** | Data Pipeline, Leakage & Preprocessing Audit | Data Engineer | High | None | **DONE** |
| **AUD-03** | Model Architectures, Training & Checkpoints Audit | ML Engineer | High | None | **DONE** |
| **AUD-04** | Evaluation Protocol, Clinical Metrics & XAI Audit | Evaluation & XAI Specialist | High | None | **DONE** |
| **AUD-05** | Pytest Suite, Linting & Regression Safety Audit | QA Engineer | High | None | **DONE** |
| **AUD-06** | Documentation, CLI Sync & Developer Experience Audit | Documentation Engineer | Medium | None | **DONE** |
| **RES-01** | SOTA Literature, Foundation Models & WHO TPP Clinical Synthesis | Research Specialist | High | None | **DONE** |
| **RES-02** | Formulate Architectural & Loss Function Recommendations | Research Specialist | High | RES-01 | **DONE** |
| **PM-01** | Establish Project Management Workspace & Directory | Chief Orchestrator | High | None | **DONE** |
| **PM-02** | Spawn & Configure Herdr Specialist Agents | Chief Orchestrator | High | None | **DONE** |
| **PM-03** | Consolidate Specialist Audits & Present Plan to Client | Chief Orchestrator | High | AUD-01..06 | **DONE** |
| **CLN-01** | Repository Clean-up: Purge docs, output, interim, setup.py, figures | Chief Orchestrator | High | Client Request | **DONE** |
| **DAT-02** | Fix Dual-Representation Zero-Mask Normalization Artifact | Data Engineer | High | None | **DONE** |
| **DAT-04** | Construct Multi-Site Patient-Stratified Benchmark Dataset | Data Engineer | High | None | **DONE** |
| **MOD-05** | Implement Focal Loss & Class-Weighted Cross-Entropy | ML Engineer | High | None | **DONE** |
| **MOD-06** | Train Multi-Site DINOv2 & DenseNet Checkpoints on H200 GPU | ML Engineer | High | None | **DONE** |
| **MOD-07** | Build & Optimize Heterogeneous Multi-Modal ViT+CNN Ensemble | ML Engineer | High | None | **DONE** |
| **MOD-08** | Train DINOv2-Base & SOTA Multi-Architecture Optimization (98.89% Acc, 99.49% Spec) | ML Engineer | High | MOD-07 | **DONE** |
| **MOD-09** | SOTA Multi-Scale Heterogeneous Ensemble (DINOv2-Large, ConvNeXt, DINOv2-Top4, Tri-Rep, TTA) | ML Engineer | High | HOSP-04 | **DONE** |
| **XAI-01** | Implement Clinical Operating Threshold Optimization (WHO TPP) | Evaluation & XAI Specialist | High | None | **DONE** |
| **HOSP-01** | Multi-Hospital Cohort Isolation & Source Provenance Tagging in Manifest | Data Engineer | High | None | **DONE** |
| **HOSP-02** | Independent Hospital Dataset Builder & Boundary Validation | Data Engineer | High | HOSP-01 | **DONE** |
| **HOSP-03** | Per-Hospital Stratified Evaluation & Metric Breakdown Module | Evaluation & XAI Specialist | High | HOSP-02 | **DONE** |
| **HOSP-04** | Leave-One-Hospital-Out (LOHO) Cross-Validation Training Pipeline | ML Engineer | High | HOSP-02 | **DONE** |
| **HOSP-05** | Cross-Site Generalization, Domain Shift & Calibration Analysis | Evaluation & XAI Specialist | High | HOSP-03, HOSP-04 | **DONE** |
| **HOSP-06** | LOHO CLI Integration, Automated Reporting & Test Coverage | Software Architect | Medium | HOSP-04, HOSP-05 | **DONE** |
| **DECONF-01** | Diagnostic Audit of NIH Shortcut Learning & Intensity/Border Confounding | Research Specialist | High | None | **DONE** |
