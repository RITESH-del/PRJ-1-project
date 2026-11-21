# Software Architecture & Technical Debt Audit Report

**Author:** Software Architect Agent  
**Date:** November 21, 2026  
**Repository:** [TB_Detection_Model](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model)  
**Package:** `tb-detection-model` (v0.1.0)  
**Status:** COMPLETE / ACTIONABLE  
**Target File:** [SOFTWARE_ARCHITECT_AUDIT.md](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/project-management/AGENT_REPORTS/SOFTWARE_ARCHITECT_AUDIT.md)

---

## 1. Executive Summary

An architectural and technical debt audit was performed across the **TB Detection Model** repository. The project has evolved from an initial scaffold (based on DrivenData's Cookiecutter Data Science template) into an end-to-end deep learning and radiomics package centered around [`src/tb_detection_model/`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model) with support for Vision Transformer (DINOv2), DenseNet-121, `timm` backbones, interactive CLI/REPL interfaces, and clinical evaluation reporting.

While the baseline functionality is operational (129/129 pytest unit tests pass), this rapid expansion has introduced significant architectural coupling, packaging ambiguities, performance bottlenecks, and configuration fragmentation.

### Overall Architectural Health Scorecard

| Architectural Dimension | Grade | Status | Key Risk / Observation |
| :--- | :---: | :---: | :--- |
| **Package Boundaries & Layout** | **C+** | High Debt | Dual-hierarchy: canonical `tb_detection_model` vs legacy shims in `src/data`, `src/features`, `src/models`, `src/visualization`. Three competing import paths. |
| **Packaging & Build System** | **B-** | Moderate Debt | `uv_build` packages only `tb_detection_model` (shims fail in wheel distributions). Obsolete [`setup.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/setup.py) naming package `'src'`. Undeclared direct dependencies (`rich`, `prompt-toolkit`). |
| **Configuration Architecture** | **C** | High Debt | Fragmented across `DatasetConfig`, `ModelConfig`, and `TrainConfig`. Inverted dependency (`config.py` imports `data.make_dataset`). `config show` & `validate` silently ignore `[model]`. |
| **CLI & Interface Layer** | **D+** | Severe Debt | Monolithic [`cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py) (1,445 lines). Cold-start latency of **9.09s** for `--version` due to eager torch/transformers imports. Raw Kubernetes Pod JSON orchestration embedded in CLI parser. |
| **Subsystem Integration** | **C** | Moderate Debt | [`build_features.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/features/build_features.py) and [`visualize.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/visualization/visualize.py) are isolated silos unexposed in CLI; plotting logic duplicated inside `predict_model.py`. |
| **Test & QA Foundations** | **A-** | Low Debt | 129 passing unit tests; zero flake8 errors. Tests suffer from inconsistent import pathways. |

---

## 2. Repository Structure & Package Boundaries

### 2.1 Current Directory Topology
The codebase exhibits a hybrid structure where a modern Python package lives alongside an older flat directory layout:

```text
src/
├── __init__.py                                 <-- Treats src as a package
├── data/                                       <-- Legacy shims
│   ├── create_interim.py
│   ├── extract.py
│   ├── make_dataset.py
│   └── validate_processed.py
├── features/                                   <-- Legacy shim
│   └── build_features.py
├── models/                                     <-- Legacy shims
│   ├── predict_model.py
│   └── train_model.py
├── visualization/                              <-- Legacy shim
│   └── visualize.py
└── tb_detection_model/                         <-- Canonical Source Tree
    ├── __init__.py
    ├── __main__.py
    ├── cli.py                                  <-- Monolithic CLI (1,445 lines)
    ├── config.py                               <-- Configuration parser (581 lines)
    ├── repl.py                                 <-- Interactive shell
    ├── status.py                               <-- Diagnostics doctor
    ├── wizard.py                               <-- Interactive workflow wizard
    ├── data/
    │   ├── create_interim.py
    │   ├── extract.py
    │   ├── make_dataset.py                     <-- Source of truth data builder
    │   └── validate_processed.py               <-- Processed data validator
    ├── features/
    │   └── build_features.py                   <-- Statistical & GLCM radiomics
    ├── models/
    │   ├── metadata.py                         <-- Model cards and benchmarks
    │   ├── predict_model.py                    <-- Inference & evaluation
    │   └── train_model.py                      <-- DINOv2 / DenseNet / timm training
    └── visualization/
        └── visualize.py                        <-- Publication-quality plotting
```

### 2.2 The "Three-Path" Import Anomaly
Because both `/projects/TB_Detection_Model` and `/projects/TB_Detection_Model/src` are injected into Python's `sys.path` (via the editable `.pth` file in `.venv`), modules can be imported across three incompatible paradigms:

1. **Canonical Package Path:**  
   `from tb_detection_model.models.train_model import TBDataset` (Used in [`notebooks/03_densenet121_training_results.ipynb`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/notebooks/03_densenet121_training_results.ipynb#L80) and [`tests/test_model.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_model.py#L19)).
2. **Src Root Path:**  
   `from src.tb_detection_model.cli import app` (Used in [`tests/test_cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_cli.py#L10), [`tests/test_status.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_status.py#L10), [`tests/test_repl.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_repl.py#L15), [`tests/test_wizard.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_wizard.py#L10)).
3. **Legacy Shim Path:**  
   `from src.data.make_dataset import build_dataset` (Used in [`tests/test_make_dataset.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_make_dataset.py#L10)).

**Architectural Risk:** In Python, `src.tb_detection_model.config` and `tb_detection_model.config` resolve to **two distinct module instances** in `sys.modules`. Any module-level singletons, typed dataclass comparisons, or `isinstance` checks between objects created across these paths can fail unexpectedly.

### 2.3 Wheel Distribution Boundary Disconnect
When built via the official build backend specified in [`pyproject.toml`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/pyproject.toml#L27) (`uv_build`), the resulting distribution wheel contains:
- `tb_detection_model/*` (25 files)
- Distribution metadata

**Critical Finding:** `uv_build` automatically detects `src/tb_detection_model` as the package directory and **excludes** `src/data/`, `src/features/`, `src/models/`, `src/visualization/`, and `src/__init__.py`.  
As a consequence, the legacy shims **only work in local Git developer checkouts with editable `.pth` files**. Any user or CI/CD system installing the wheel via `pip install tb_detection_model-0.1.0-py3-none-any.whl` will receive `ModuleNotFoundError: No module named 'src'` or `ModuleNotFoundError: No module named 'data'`. The legacy shims are broken outside of the local repository checkout.

### 2.4 Subsystem Isolation & Siloed Utilities
- **Feature Extraction Silo:** [`src/tb_detection_model/features/build_features.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/features/build_features.py) provides 360 lines of statistical moments, GLCM texture analysis, and bilateral lung symmetry calculations. However, it is never called by the dataset pipeline, never called by model training, and has no CLI entry point.
- **Visualization Silo & Duplication:** [`src/tb_detection_model/visualization/visualize.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/visualization/visualize.py) provides 310 lines of figure generation (`plot_confusion_matrix`, `plot_roc_curve`, `plot_precision_recall_curve`, `plot_case_studies`, `plot_model_comparison_bar`). Despite this, [`src/tb_detection_model/models/predict_model.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/models/predict_model.py#L421-L513) completely re-implements inline matplotlib subplots for confusion matrices and ROC curves.

---

## 3. Build System, Entry Points & Packaging Analysis

### 3.1 [`pyproject.toml`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/pyproject.toml) Review
```toml
[project]
name = "tb-detection-model"
version = "0.1.0"
description = "Add your description here"   # <-- Defect: Unfilled template placeholder
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "ipykernel>=7.4.0",                     # <-- Defect: Jupyter runtime in core dependencies
    "jupyterlab>=4.6.4",                    # <-- Defect: Heavy interactive IDE in core dependencies
    "matplotlib>=3.11.2",
    "numpy>=2.0",
    "opencv-python-headless>=4.10",
    "scikit-learn>=1.9.1",
    "timm>=1.0.30",
    "torch>=2.14.1",
    "torchvision>=0.29.1",
    "transformers>=5.19.0",
    "typer>=0.15",
]

[project.scripts]
tb-detection-model = "tb_detection_model:main"

[build-system]
requires = ["uv_build>=0.12.13,<0.13.0"]
build-backend = "uv_build"

[dependency-groups]
dev = [
    "ipykernel>=7.4.0",
    "jupyterlab>=4.6.4",
    "pytest>=8.0",
    "flake8>=7.0",
]
```

#### Identified Packaging Defects
1. **Missing Direct Dependencies:**
   - [`prompt-toolkit`](https://pypi.org/project/prompt-toolkit/) is imported directly in [`repl.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/repl.py#L11-L24) (`PromptSession`, `NestedCompleter`, `PathCompleter`).
   - [`rich`](https://pypi.org/project/rich/) is imported directly in [`repl.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/repl.py#L25), [`status.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/status.py#L14), and [`wizard.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/wizard.py#L9).
   - Neither `prompt-toolkit` nor `rich` are listed in `dependencies` in `pyproject.toml`. They only function because `typer` and `ipykernel` happen to pull them transitively. In a minimal installation, the REPL and Status screens will crash.
2. **Dependency Bloat:**
   - `ipykernel` and `jupyterlab` are listed under production `dependencies` AND under `dependency-groups.dev`. Heavy notebook servers should never be mandatory dependencies for a model CLI.
3. **Obsolete [`setup.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/setup.py):**
   - Contains:
     ```python
     setup(
         name='src',
         packages=find_packages(),
         version='0.1.0',
         description='A short description of the project.',
         author='Your name (or your organization/company/team)',
         license='MIT',
     )
     ```
   - Claims package name is `'src'` with author `'Your name'`. Any legacy tool invoking `pip install -e .` without PEP 517 will attempt to build an invalid `'src'` distribution package.

### 3.2 [`requirements.txt`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/requirements.txt) vs [`pyproject.toml`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/pyproject.toml) Drift
There is active divergence between the package management systems:
- `requirements.txt` specifies `torch>=2.1.0`, while `pyproject.toml` pins `torch>=2.14.1`.
- `requirements.txt` specifies `transformers>=4.40.0`, while `pyproject.toml` specifies `transformers>=5.19.0`.
- `requirements.txt` includes `prompt-toolkit>=3.0.0`, `huggingface-hub>=0.23.0`, `python-dotenv>=1.0.0`, `Sphinx>=7.0.0`, `awscli>=1.30.0` (all missing from `pyproject.toml`).
- [`Makefile`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/Makefile#L20-L28) has `make sync` (`uv sync`) vs `make requirements` (`pip install -r requirements.txt`). Developers using `make requirements` will install an incompatible environment compared to `uv sync`.

---

## 4. Configuration Architecture & Data Contracts

### 4.1 Inverted Architecture Dependency
In a clean architecture, the configuration layer defines pure declarative models and schemas that application domains consume:
$$\text{Domain (Data, Models)} \longrightarrow \text{Config Layer}$$

In [`src/tb_detection_model/config.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/config.py#L12-L16), this relationship is inverted:
```python
from .data.make_dataset import (
    CONFIG as DEFAULT_DATASET_CONFIG,
    ConfigurationError,
    DatasetConfig,
)
```
The central configuration engine imports domain classes directly from `data.make_dataset`. If `make_dataset.py` were to import `config.py`, a circular dependency would trigger immediately.

### 4.2 Triple Configuration Schema Fragmentation
There are currently **three disconnected configuration dataclasses** across the codebase:
1. `DatasetConfig` ([`src/tb_detection_model/data/make_dataset.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/data/make_dataset.py#L40-L95)): Contains raw directory, processed directory, target size, ROI modes, CLAHE parameters, and archive splits.
2. `ModelConfig` ([`src/tb_detection_model/config.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/config.py#L26-L50)): Contains model name, batch size, learning rates, epochs, top-k blocks, and dual representation.
3. `TrainConfig` ([`src/tb_detection_model/models/train_model.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/models/train_model.py#L42-L70)): Defines internal training parameters (`weight_decay`, `label_smoothing`, `min_delta`, `class_weights`, `target_size`).

**Unification Defect in CLI:** Because `ModelConfig` and `TrainConfig` are separate, [`cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py#L911-L930) must manually unpack and re-map 18 separate parameters when running `model train`:
```python
model_cfg = load_model_config(config_path, overrides=overrides)
train_cfg = TrainConfig(
    data_dir=model_cfg.data_dir,
    output_dir=model_cfg.output_dir,
    model_name=model_cfg.model_name,
    epochs=model_cfg.epochs,
    batch_size=model_cfg.batch_size,
    learning_rate=model_cfg.learning_rate,
    ...
)
```
Parameters present in `TrainConfig` (such as `weight_decay = 0.05` and `label_smoothing = 0.1`) cannot be specified in [`tb-detection.toml`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tb-detection.toml) because `ModelConfig` does not define them.

### 4.3 Silent Model Configuration Omission & Validation Bypass
1. **Omission in `config show`:**  
   When running `tb-detection-model config show --json`, [`cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py#L427-L435) calls `load_config(config_path)` and formats it using `as_dict(config)`.  
   `as_dict()` only serializes `DatasetConfig`. **The entire `[model]` configuration table in `tb-detection.toml` is silently omitted from the CLI output.**
2. **Validation Bypass in `config validate`:**  
   When running `tb-detection-model config validate`, only `load_config()` is executed. It validates dataset directories and split ratios. **It never calls `_make_model_config`**. If an operator writes invalid model settings (e.g., `epochs = -1` or `learning_rate = "invalid"`), `config validate` reports `Configuration is valid` with exit code 0. The error only surfaces when training begins.

### 4.4 Brittle Override Logic
In [`config.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/config.py#L266-L310), `_apply_overrides` uses a hardcoded whitelist (`preprocessing_keys`). Adding a new configuration option requires manually updating six distinct locations:
1. The default dictionary (`_default_mapping`)
2. The override parser (`_apply_overrides`)
3. The constructor adapter (`_make_config` or `_make_model_config`)
4. The serialization helper (`as_dict` or `as_model_dict`)
5. The starter TOML template string (`STARTER_CONFIG`)
6. The target dataclass (`DatasetConfig` or `ModelConfig`)

---

## 5. CLI Architecture & Command Tree

### 5.1 Monolithic God-Module ([`src/tb_detection_model/cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py))
`cli.py` has grown into a 1,445-line monolithic module with severe responsibility sprawl:
- **Presentation Logic:** Typer command signatures, argument definitions, error rendering.
- **Orchestration Logic:** Data builder invocation, evaluation pipeline runners.
- **Infrastructure Orchestration:** Embedded Kubernetes MIG pod runner ([lines 456–583](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py#L456-L583)).
- **Argument Marshaling:** Manually collecting CLI flags into override dictionaries and pod arguments ([lines 584–699](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py#L584-L699)).

### 5.2 Critical Performance Finding: 9.09s Cold-Start Latency
Executing the simplest CLI command, `tb-detection-model --version`, was benchmarked:
```text
$ time .venv/bin/tb-detection-model --version
tb-detection-model 0.1.0

real    0m9.093s
user    0m15.337s
sys     0m4.323s
```
**Root Cause:** Lines 14–36 of [`cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py#L14-L36) execute eager top-level imports:
- `from torch.utils.data import DataLoader`
- `from .models.predict_model import ...`
- `from .models.train_model import ...`
- `from .models.metadata import ...`
- `from .wizard import run_wizard`
- `from .repl import start_repl`

When `cli.py` is loaded, Python initializes PyTorch, torchvision, timm, transformers, CUDA C++ extension bindings, and matplotlib. Even trivial commands (`--help`, `--version`, `config show`) block for ~9 seconds.

### 5.3 Embedded Cluster Infrastructure Violation
Lines 456–583 contain `_run_k8s_gpu_job(cmd_args: list[str])`. This function generates a raw Kubernetes JSON manifest string and executes shell commands via `subprocess.run(["bash", "-c", "kubectl ..."])`:
- It contains hardcoded paths (`/home/dgx-s-bmu-soet-240609`).
- It contains hardcoded cluster namespaces (`dgx-s-bmu-soet-240609-restricted`).
- It contains hardcoded environment module loads (`source /etc/profile.d/modules.sh && module load kubernetes/BMU-Cluster/1.32.11-1.1`).
- It contains hardcoded MIG GPU slices (`nvidia.com/mig-1g.18gb`).

This belongs in an infrastructure runner module (`tb_detection_model.infrastructure.cluster`), not directly inside the command-line interface module.

### 5.4 Command Tree & Namespace Clutter
The current CLI tree has multiple redundant alias commands registered at root:
- `tb-detection-model status` == `tb-detection-model doctor`
- `tb-detection-model wizard` == `tb-detection-model guide`
- `tb-detection-model repl` == `tb-detection-model shell` == `tb-detection-model interactive`

Furthermore, legacy commands `data extract` and `data interim` remain prominently exposed, despite [`AGENTS.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/AGENTS.md#L305-L310) stating: *"Do not use legacy extraction or interim sampling for the current processed dataset pipeline."*

---

## 6. Comprehensive Technical Debt Matrix

| ID | Domain | Severity | Impact / Technical Debt Description | Remediation Strategy |
| :---: | :--- | :---: | :--- | :--- |
| **TD-01** | **Architecture** | **CRITICAL** | **Eager Import Cold-Start Latency:** Top-level PyTorch/Transformers imports in `cli.py` cause a 9.09s delay on `--version` and `--help`. | Refactor CLI with lazy command imports; defer `torch` and `transformers` until command execution. |
| **TD-02** | **Packaging** | **HIGH** | **Wheel Packaging Disconnect:** `uv_build` does not package `src/data`, `src/features`, `src/models`, or `src/visualization`. Shims fail outside git checkout. | Deprecate legacy `src/` shims; transition test suite and documentation strictly to `tb_detection_model`. |
| **TD-03** | **Configuration** | **HIGH** | **Silent Config Validation & Show Bypass:** `config show` and `config validate` do not inspect or display `[model]` parameters. | Unify configuration schema into `ExperimentConfig`; validate both `dataset` and `model` sections. |
| **TD-04** | **Packaging** | **HIGH** | **Undeclared Direct Dependencies:** `prompt-toolkit` and `rich` are imported directly in `repl.py` and `status.py` but missing from `pyproject.toml`. | Add `prompt-toolkit>=3.0` and `rich>=13.0` to `dependencies` in `pyproject.toml`. |
| **TD-05** | **Architecture** | **HIGH** | **Inverted Configuration Dependency:** `config.py` imports `DatasetConfig` from `data.make_dataset` instead of defining schemas centrally. | Extract configuration schemas into a pure domain-independent core (`tb_detection_model.core.config`). |
| **TD-06** | **Architecture** | **MEDIUM** | **Triple Configuration Fragmentation:** `DatasetConfig`, `ModelConfig`, and `TrainConfig` require manual 18-parameter unpacking in `cli.py`. | Merge `ModelConfig` and `TrainConfig` into a single authoritative training schema. |
| **TD-07** | **Code Hygiene** | **MEDIUM** | **CLI God-Module:** `cli.py` is 1,445 lines long, violating Single Responsibility by bundling presentation, orchestration, and k8s execution. | Decompose `cli.py` into a modular package (`tb_detection_model.cli.*`). |
| **TD-08** | **Infrastructure** | **MEDIUM** | **Hardcoded Cluster Runner:** `_run_k8s_gpu_job` in `cli.py` contains hardcoded user paths, cluster modules, and namespaces. | Extract into `infrastructure.k8s_runner` with environment variable and TOML configuration fallbacks. |
| **TD-09** | **Subsystems** | **MEDIUM** | **Siloed Radiomics & Duplicate Plotting:** `build_features.py` is uncalled; `predict_model.py` duplicates plotting logic instead of using `visualize.py`. | Wire `visualize.py` into evaluation reports; expose `tb-detection-model feature extract`. |
| **TD-10** | **Packaging** | **MEDIUM** | **Obsolete `setup.py` & Dependency Drift:** `setup.py` names package `'src'`; `requirements.txt` disagrees with `pyproject.toml`. | Remove or modernize `setup.py` to match `pyproject.toml`; synchronize `requirements.txt` via `uv pip compile`. |
| **TD-11** | **QA / Tests** | **LOW** | **Inconsistent Test Imports:** Tests randomly alternate between `import src.xxx` and `import tb_detection_model.xxx`. | Standardize all 12 test modules to import from `tb_detection_model`. |
| **TD-12** | **Documentation** | **LOW** | **Documentation Target Size Drift:** `AGENTS.md` states target size is 224x224, while `make_dataset.py` and `tb-detection.toml` default to 518x518. | Align `AGENTS.md` with DINOv2 518x518 defaults and document dynamic resolution support. |

---

## 7. Target Architectural Refactoring Strategy

### 7.1 Target Repository Layout

The proposed target architecture establishes a clean, decoupled, layered package structure while preserving 100% backward compatibility for all existing CLI commands, configuration files, and Python scripts:

```text
src/
├── data/                                   <-- Backwards-compatibility facades
│   └── make_dataset.py                     <-- Issues DeprecationWarning, re-exports canonical
├── tb_detection_model/
│   ├── __init__.py                         <-- Exports __version__, AppConfig, main
│   ├── __main__.py
│   ├── core/                               <-- Pure domain schemas & exceptions
│   │   ├── __init__.py
│   │   ├── config.py                       <-- Unified ExperimentConfig, DatasetConfig, ModelConfig
│   │   └── exceptions.py                   <-- TBDetectionError hierarchy
│   ├── cli/                                <-- Modular CLI command tree
│   │   ├── __init__.py                     <-- Typer app assembly & lazy command loaders
│   │   ├── data.py                         <-- data build, validate, extract, interim
│   │   ├── model.py                        <-- model train, evaluate, predict, pull, list, info
│   │   ├── config.py                       <-- config init, show, validate
│   │   ├── feature.py                      <-- feature extract (new command)
│   │   └── interactive.py                  <-- repl, wizard, status
│   ├── data/
│   │   ├── __init__.py
│   │   ├── make_dataset.py                 <-- Ingestion, patient grouping, preprocessing
│   │   └── validate_processed.py           <-- Integrity, header & split leakage audit
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py               <-- GLCM, moments, symmetry radiomics
│   ├── models/
│   │   ├── __init__.py
│   │   ├── architectures.py                <-- DINOv2, DenseNet121, timm model factories
│   │   ├── train_model.py                  <-- Pure training loop & early stopping
│   │   ├── predict_model.py                <-- Inference & clinical metrics
│   │   └── metadata.py                     <-- HF Hub registry & benchmarks
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── visualize.py                    <-- Canonical plotting for reports & XAI
│   └── infrastructure/
│       ├── __init__.py
│       └── k8s_runner.py                   <-- Configurable Kubernetes MIG GPU runner
```

---

### 7.2 Five-Phase Refactoring Roadmap

```mermaid
flowchart TD
    P1["Phase 1: Packaging & Dependency Hygiene"] --> P2["Phase 2: Configuration Unification & Schema Hardening"]
    P2 --> P3["Phase 3: CLI Modularization & Lazy Loading"]
    P3 --> P4["Phase 4: Subsystem Integration & Facade Modernization"]
    P4 --> P5["Phase 5: Test Standardization & Verification Gates"]

    classDef phase fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    class P1,P2,P3,P4,P5 phase;
```

#### Phase 1: Packaging & Dependency Hygiene
- **Goal:** Resolve build anomalies, undeclared dependencies, and conflicting setup files.
- **Actions:**
  1. Add `prompt-toolkit>=3.0.0` and `rich>=13.0.0` to `dependencies` in [`pyproject.toml`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/pyproject.toml).
  2. Move `ipykernel` and `jupyterlab` from core `dependencies` to optional extra `[project.optional-dependencies] notebook = [...]`.
  3. Update package description in `pyproject.toml` from `"Add your description here"` to `"Computer-aided tuberculosis detection from chest radiographs using deep learning and radiomics"`.
  4. Modernize or remove [`setup.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/setup.py) to prevent installation of dummy `'src'` packages.
  5. Synchronize [`requirements.txt`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/requirements.txt) with `pyproject.toml` using `uv pip compile`.

#### Phase 2: Configuration Unification & Schema Hardening
- **Goal:** Eliminate schema fragmentation and inverted dependencies; ensure 100% config validation.
- **Actions:**
  1. Create `tb_detection_model.core.config` defining a unified `ExperimentConfig` containing:
     - `dataset: DatasetConfig`
     - `preprocessing: PreprocessingConfig`
     - `model: ModelConfig`
     - `logging: LoggingConfig`
  2. Merge `TrainConfig` into `ModelConfig` so parameters like `weight_decay`, `label_smoothing`, and `min_delta` are first-class TOML fields.
  3. Update `load_config()` to load the unified `ExperimentConfig`.
  4. Update `tb-detection-model config show` to serialize both `dataset` and `model` sections in JSON and text.
  5. Update `tb-detection-model config validate` to rigorously validate model parameters (`learning_rate > 0`, `epochs > 0`, valid model architectures) before processing starts.

#### Phase 3: CLI Modularization & Lazy Loading
- **Goal:** Reduce cold-start latency from 9.09s to under 0.20s; separate CLI routing from cluster infrastructure.
- **Actions:**
  1. Decompose [`src/tb_detection_model/cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/cli.py) into dedicated command submodules:
     - `cli/data.py`
     - `cli/model.py`
     - `cli/config.py`
     - `cli/interactive.py`
  2. Implement lazy imports within command handlers:
     ```python
     @model_app.command("train")
     def train_command(...):
         # Defer heavy deep learning imports until the train command is invoked
         from ..models.train_model import train_model
         ...
     ```
  3. Extract `_run_k8s_gpu_job` into `tb_detection_model.infrastructure.k8s_runner`, accepting configurable namespaces, image names, and host paths from environment variables (`K8S_NAMESPACE`, `K8S_HOST_PATH`) or TOML configuration.

#### Phase 4: Subsystem Integration & Facade Modernization
- **Goal:** Eliminate duplicate code; integrate radiomics into CLI; formalize backwards-compatibility shims.
- **Actions:**
  1. Refactor [`predict_model.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/models/predict_model.py) to call plotting routines directly from [`tb_detection_model.visualization.visualize`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection_model/visualization/visualize.py), removing ~120 lines of redundant matplotlib code.
  2. Expose radiomic feature extraction via `tb-detection-model feature extract` to enable tabular feature generation for baseline ML models.
  3. Add `warnings.warn("Importing from src.data is deprecated; use tb_detection_model.data", DeprecationWarning, stacklevel=2)` to all compatibility shims in `src/data/`, `src/features/`, `src/models/`, `src/visualization/`.

#### Phase 5: Test Suite Standardization & Verification Gates
- **Goal:** Ensure regression safety and clean test architecture.
- **Actions:**
  1. Standardize import paths in [`tests/test_cli.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_cli.py), [`tests/test_make_dataset.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_make_dataset.py), [`tests/test_status.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_status.py), [`tests/test_repl.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_repl.py), and [`tests/test_wizard.py`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/tests/test_wizard.py) to use `from tb_detection_model...`.
  2. Configure pytest markers (`@pytest.mark.slow`, `@pytest.mark.gpu`) to allow quick local unit testing (`pytest -m "not slow"`) separate from full neural network model loading tests.
  3. Synchronize [`AGENTS.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/AGENTS.md) and [`architecture.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/architecture.md) with actual target sizes (518x518 default, 224x224 compatible).

---

## 8. Backwards Compatibility & Non-Breaking Migration Strategy

To adhere strictly to [`AGENTS.md`](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/AGENTS.md) and client instructions, every existing external interface must remain 100% operational throughout and after the refactoring:

| Existing Interface | Migration Compatibility Guarantee |
| :--- | :--- |
| **CLI Command:** `tb-detection-model data build` | Unchanged. All existing CLI flags (`--train-archive`, `--target-size`, `--seed`) remain identical. |
| **CLI Command:** `tb-detection-model model train` | Unchanged. Full flag compatibility preserved; lazy loading improves startup. |
| **CLI Command:** `tb-detection-model repl` | Unchanged. History file, autocompletion, shortcuts, and wizard integrations remain intact. |
| **Config File:** `tb-detection.toml` | Unchanged. All current TOML keys and section headers (`[dataset]`, `[preprocessing]`, `[model]`) remain valid. |
| **Script Execution:** `python src/data/make_dataset.py` | Preserved via thin wrapper with `DeprecationWarning` pointing to canonical module. |
| **Notebook Imports:** `from tb_detection_model.models.train_model import TBDataset` | Unchanged. Core module exports remain identical. |
| **Pytest Suite:** `.venv/bin/pytest -q` | 100% pass rate preserved across all 129 test fixtures. |

---

## 9. Conclusion & Next Steps

This audit establishes a concrete blueprint for transforming the TB Detection Model codebase from an organic prototype into a modular, production-grade deep learning and radiomics package.

### Recommended Immediate Action:
Upon client approval of this audit and plan, proceed with **Task REF-01** (Architecture Refactoring & Facade Unification) following the 5-phase roadmap outlined in Section 7.2.
