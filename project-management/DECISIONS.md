# Architectural Decisions Log

## ADR-001: Agent Orchestration Topology using Herdr
- **Date:** 2026-11-21
- **Status:** ACCEPTED
- **Context:** The TB Detection Model refactoring requires coordinating six distinct engineering domains (Architecture, Data, ML, Evaluation/XAI, QA, Documentation).
- **Decision:** Spawn and manage six dedicated `agy` agents in workspace `w19` organized into three thematic tabs:
  - Tab 1 (`Architecture-and-Data`): `tb-orchestrator` (Orchestrator), `tb-architect` (Architect), `tb-data-eng` (Data Engineer).
  - Tab 2 (`Modeling-and-Evaluation`): `tb-ml-eng` (ML Engineer), `tb-eval-xai` (Evaluation & XAI Specialist).
  - Tab 3 (`QA-and-Documentation`): `tb-qa-eng` (QA Engineer), `tb-doc-eng` (Documentation Engineer).
- **Consequences:** Provides dedicated interactive terminal context for each specialist without window crowding; enables asynchronous background execution, log inspection, and precise inter-agent coordination.

## ADR-002: Package Layout & Source Tree Canonical Path
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** The repository currently has code in `src/tb_detection_model/` and legacy wrapper scripts in `src/data/`, `src/features/`, `src/models/`, `src/visualization/`.
- **Decision:** Maintain `src/tb_detection_model/` as the single source of truth for all modules, and keep lightweight import shims in `src/` to prevent breaking existing scripts or backward compatibility while migrating all CLI commands and tests to the package namespace.
- **Consequences:** Eliminates code duplication, prevents circular imports, and aligns with modern Python packaging standards (`pyproject.toml` + `uv_build`).

## ADR-003: Lazy Loading for CLI Entry Points
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** `cli.py` has a 9.09-second cold-start latency due to top-level imports of PyTorch, torchvision, and Transformers even when executing trivial commands like `--help` or `config validate`.
- **Decision:** Adopt lazy, deferred imports inside subcommand callbacks (e.g., importing torch only inside `train_command`, `predict_command`, `evaluate_command`).
- **Consequences:** Reduces CLI discovery and command invocation latency from 9.09s to under 0.5s with zero impact on training or inference performance.

## ADR-004: Clinical CAD Operating Threshold Protocol
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** Current model predictions are evaluated at a fixed probability threshold of 0.5, which leads to clinically unacceptable sensitivity for models with shifted probability distributions (e.g. DenseNet121 at 32.7% sensitivity).
- **Decision:** Implement validation-calibrated operating points:
  1. High-Sensitivity Triage Operating Point (WHO target: Sensitivity $\ge 90\%$).
  2. Balanced Operating Point (Youden's J-statistic: $J = \text{Sensitivity} + \text{Specificity} - 1$).
  3. Report performance at both operating points alongside the standard 0.5 threshold.
- **Consequences:** Accurately reflects model screening efficacy and clinical utility while preventing missed active TB cases.

## ADR-005: PyTorch Native Grad-CAM Integration
- **Date:** 2026-11-21
- **Status:** PROPOSED (Pending Client Approval)
- **Context:** `visualize.py` currently only provides an image-overlay utility for pre-existing arrays and lacks an explainability engine.
- **Decision:** Implement native PyTorch hook-based Grad-CAM for CNN backbones (DenseNet121 last dense block) and cross-attention roll-out / token attribution for DINOv2 Vision Transformers.
- **Consequences:** Fulfills clinical explainability requirements without introducing heavy external dependencies like Captum or complex multi-threaded SHAP overhead.
