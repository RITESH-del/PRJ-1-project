# Project Task Board

| Task ID | Task Description | Owner | Priority | Dependencies | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AUD-01** | Software Architecture & Module Hierarchy Audit | Software Architect | High | None | **DONE** |
| **AUD-02** | Data Pipeline, Leakage & Preprocessing Audit | Data Engineer | High | None | **DONE** |
| **AUD-03** | Model Architectures, Training & Checkpoints Audit | ML Engineer | High | None | **DONE** |
| **AUD-04** | Evaluation Protocol, Clinical Metrics & XAI Audit | Evaluation & XAI Specialist | High | None | **DONE** |
| **AUD-05** | Pytest Suite, Linting & Regression Safety Audit | QA Engineer | High | None | **DONE** |
| **AUD-06** | Documentation, CLI Sync & Developer Experience Audit | Documentation Engineer | Medium | None | **DONE** |
| **PM-01** | Establish Project Management Workspace & Directory | Chief Orchestrator | High | None | **DONE** |
| **PM-02** | Spawn & Configure Herdr Specialist Agents | Chief Orchestrator | High | None | **DONE** |
| **PM-03** | Consolidate Specialist Audits & Present Plan to Client | Chief Orchestrator | High | AUD-01..06 | **DONE** |
| **CLN-01** | Repository Clean-up: Purge docs, output, interim, setup.py, figures | Chief Orchestrator | High | Client Request | **DONE** |
| **REF-01** | Package Layout Unification & Deprecation of Shims | Software Architect | High | Client Approval | **READY** |
| **REF-02** | CLI Lazy Loading to Eliminate 9s Cold-Start Latency | Software Architect | High | Client Approval | **READY** |
| **REF-03** | Decouple Config & Add Complete [model] Schema Validation | Software Architect | Medium | Client Approval | **READY** |
| **REF-04** | Update pyproject.toml Dependencies (rich, prompt-toolkit) | Software Architect | High | Client Approval | **READY** |
| **DAT-01** | Pass Lung Field Masks into Feature Table Extraction | Data Engineer | High | Client Approval | **READY** |
| **DAT-02** | Fix Dual-Representation Zero-Mask Normalization Artifact | Data Engineer | High | Client Approval | **READY** |
| **DAT-03** | Archive Deduplication & Safe Ingestion Clean-Up Strategy | Data Engineer | Medium | Client Approval | **READY** |
| **MOD-01** | PyTorch DataLoader Deterministic Seeding & CUDA Flags | ML Engineer | High | Client Approval | **READY** |
| **MOD-02** | Fix DenseNet121 Checkpoint Parameter Key Duplication | ML Engineer | Medium | Client Approval | **READY** |
| **MOD-03** | Checkpoint Dynamic Target Resolution Inference | ML Engineer | High | Client Approval | **READY** |
| **MOD-04** | Kubernetes MIG Pod Lifecycle & Resource Cleanup Trap | ML Engineer | Medium | Client Approval | **READY** |
| **XAI-01** | Implement Clinical Operating Threshold Optimization | Evaluation & XAI Specialist | High | Client Approval | **READY** |
| **XAI-02** | Implement PyTorch Native Grad-CAM & Attention Saliency | Evaluation & XAI Specialist | High | Client Approval | **READY** |
| **XAI-03** | Add PR-AUC, ECE Calibration & 95% Confidence Intervals | Evaluation & XAI Specialist | High | Client Approval | **READY** |
| **XAI-04** | Enforce CAD Research Disclaimers & Safety Boundaries | Evaluation & XAI Specialist | High | Client Approval | **READY** |
| **QA-01** | Add pytest Markers (@pytest.mark.slow) for Neural Nets | QA Engineer | Medium | Client Approval | **READY** |
| **QA-02** | Add End-to-End CLI Integration Tests (model evaluate, etc.) | QA Engineer | High | Client Approval | **READY** |
| **QA-03** | Modernize test_environment.py (Python >= 3.12 Check) | QA Engineer | Low | Client Approval | **READY** |
| **DOC-01** | Rewrite README.md Reflecting Modern Production System | Documentation Engineer | High | Client Approval | **READY** |
| **DOC-02** | Resolve Contradictions in AGENTS.md and CONTRIBUTING.md | Documentation Engineer | High | Client Approval | **READY** |
| **DOC-03** | Fix Sphinx Documentation Scaffold (`docs/`) | Documentation Engineer | Medium | Client Approval | **READY** |
