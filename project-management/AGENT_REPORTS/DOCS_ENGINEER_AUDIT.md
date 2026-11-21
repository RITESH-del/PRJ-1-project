# Documentation, Architectural Sync & Developer Experience Audit (AUD-06)

**Agent Role:** Documentation Engineer  
**Date:** November 21, 2026  
**Status:** Complete  
**Scope:** `README.md`, `AGENTS.md`, `architecture.md`, `CONTRIBUTING.md`, `RULES.md`, `docs/` Sphinx scaffold, CLI `--help` surface, developer environment, and package tooling.

---

## 1. Executive Summary

A comprehensive documentation, architectural synchronization, and developer experience audit was conducted across the `TB Detection Model` repository. 

### Key Findings:
1. **Implementation Has Outpaced Legacy Documentation:** The implementation in `src/tb_detection_model/` is remarkably advanced and mature—featuring complete patient-stratified data generation, an end-to-end dataset integrity/leakage validator, radiomic feature extraction (GLCM, moments, bilateral symmetry), PyTorch deep learning training loops (DINOv2, DenseNet-121, `timm`), comprehensive clinical evaluation (ROC-AUC, PR-AUC, confusion matrices), prompt-toolkit REPL, system diagnostics doctor, and an interactive wizard.
2. **Severe Contradictions in Agent & Contributing Docs:** Both `AGENTS.md` and `CONTRIBUTING.md` contain acute internal contradictions. Early sections claim that *"Feature extraction, model training, prediction, and visualization modules are currently placeholders"* and that *"`data validate` intentionally fails with an unsupported message because `src/data/validate_processed.py` references undefined helpers"*. Furthermore, `AGENTS.md` still asserts that *"PyTorch, TensorFlow, CUDA, and GPU training are not currently part of the project dependencies"*. Yet later sections of the very same documents provide production instructions and scripts for DINOv2 and DenseNet training on CUDA/k8s-GPU.
3. **`README.md` is Severely Outdated:** The top-level `README.md` still carries Cookiecutter template defaults (`project_name`, *"A short description of the project"*, `#cookiecutterdatascience`), references a non-existent `make train` command, documents legacy `setup.py` instead of `uv`, omits the canonical `src/tb_detection_model/` layout, and completely omits the entire `model`, `repl`, `status`, and `wizard` CLI commands.
4. **Sphinx Documentation Scaffold (`docs/`) is Broken & Stale:** Executing `make -C docs html` immediately fails with `make: sphinx-build: No such file or directory`. `Sphinx` is not declared as a dependency in `pyproject.toml`. The documentation files (`conf.py`, `index.rst`, `getting-started.rst`, `commands.rst`) contain untouched template boilerplate referencing `project_name` and an unconfigured AWS S3 bucket.
5. **CLI Discovery Surface is 100% Functional:** All 22 subcommands and top-level commands across `data`, `config`, `model`, `status`/`doctor`, `wizard`/`guide`, and `repl`/`shell`/`interactive` execute without errors and display comprehensive help text. The validator (`tb-detection-model data validate`) is 100% functional (successfully audited 7,800 images across `train`, `val`, and `test` splits with zero errors and zero patient leakage).
6. **Developer Experience & Tooling Gaps:** 
   - Runtime dependencies `rich` and `prompt-toolkit` are directly imported by `status.py`, `wizard.py`, and `repl.py`, but are not declared in `pyproject.toml`.
   - `test_environment.py` only verifies Python major version 3, failing to enforce the project's `>=3.12` constraint.
   - CLI startup latency is ~3.5 seconds due to eager imports of heavy PyTorch and Transformers packages upon invoking any command (even `--help` or `status`).

---

## 2. Granular Truth Matrix: Documentation vs. Implementation

The following matrix distinguishes genuinely implemented production capabilities from stale documentation claims and genuine future backlog items:

| Component / Subsystem | Documented Claim in Legacy Docs | Actual Implementation Status | Verification Evidence / Reality |
| :--- | :--- | :--- | :--- |
| **Dataset Ingestion (`data build`)** | Implemented in `README.md`, `AGENTS.md`, `CONTRIBUTING.md` | **100% Implemented (Production)** | `src/tb_detection_model/data/make_dataset.py` processes raw ZIPs, enforces SHA-256 deduplication, groups by patient ID, and writes preprocessed PNGs + `manifest.csv`. |
| **Dataset Validation (`data validate`)** | Claimed as **"Explicit Unsupported Failure"** / "validator is incomplete" in `README.md`, `AGENTS.md`, `CONTRIBUTING.md` | **100% Implemented (Production)** | `src/tb_detection_model/data/validate_processed.py` (303 lines) completely verifies PNG magic headers, file sizes, bidirectional manifest integrity, and cross-split patient leakage. Ran live on 7,800 images with 0 errors. |
| **Legacy Compatibility (`data extract`, `interim`)** | Documented as legacy shims | **100% Implemented (Compatibility)** | `src/tb_detection_model/data/extract.py` and `create_interim.py` exist and function as legacy tools. |
| **Configuration Engine (`config {init, show, validate}`)** | Documented in `AGENTS.md`, `CONTRIBUTING.md` | **100% Implemented (Production)** | `src/tb_detection_model/config.py` (520+ lines) implements typed dataclasses (`DatasetConfig`, `PreprocessingConfig`, `ModelConfig`, etc.), TOML resolution, precedence layering, and cross-field boundary validation. |
| **Interactive REPL (`repl`, `shell`, `interactive`)** | Documented in `AGENTS.md`, `CONTRIBUTING.md`, `architecture.md` | **100% Implemented (Production)** | `src/tb_detection_model/repl.py` (537 lines) implements interactive shell with prompt-toolkit tab completion, dynamic flag suggestions, persistent history (`~/.tb_detection_history`), and shortcut commands. |
| **System Diagnostics Doctor (`status`, `doctor`)** | Documented in `AGENTS.md`, `CONTRIBUTING.md`, `architecture.md` | **100% Implemented (Production)** | `src/tb_detection_model/status.py` (562 lines) inspects OS, Python, PyTorch, CUDA hardware (GPU model, VRAM, count), dataset splits, trained models, checkpoints, and reports. Supports `--json`. |
| **Guided Workflow Wizard (`wizard`, `guide`)** | Documented in `AGENTS.md`, `CONTRIBUTING.md`, `architecture.md` | **100% Implemented (Production)** | `src/tb_detection_model/wizard.py` (275 lines) provides a rich interactive prompt-driven walkthrough for dataset generation and model training. |
| **Radiomic Feature Extraction (`features/build_features.py`)** | Stated as **"Placeholder"** in `AGENTS.md` | **100% Implemented (Production)** | `src/tb_detection_model/features/build_features.py` (345 lines) calculates 1st-order moments (skewness, kurtosis, entropy), GLCM descriptors (contrast, homogeneity, energy, correlation), bilateral lung symmetry disparity, and edge gradients. |
| **Model Training Pipeline (`model train`)** | Stated as **"Placeholder"** in `AGENTS.md`; claims no PyTorch dependency | **100% Implemented (Production)** | `src/tb_detection_model/models/train_model.py` (895 lines) implements full PyTorch training loop for DINOv2, DenseNet-121, and `timm` models with differential LR, early stopping, auto class weights, and `--k8s-gpu` flags. |
| **Model Evaluation (`model evaluate`)** | Stated as **"Placeholder"** in `AGENTS.md` | **100% Implemented (Production)** | `src/tb_detection_model/models/predict_model.py` (643 lines) computes Accuracy, Sensitivity (Recall), Specificity, Precision, F1, ROC-AUC, PR-AUC, confusion matrices, and outputs Markdown reports to `reports/`. |
| **Inference Engine (`model predict`)** | Stated as **"Placeholder"** in `AGENTS.md` | **100% Implemented (Production)** | Supports single-image and batch inference using local model checkpoints or remote Hugging Face Hub repositories (`--hf-model`). |
| **Model Registry & Hub Integration (`model {pull, list, info, benchmark}`)** | Documented in `AGENTS.md`, `CONTRIBUTING.md` | **100% Implemented (Production)** | `src/tb_detection_model/models/metadata.py` (484 lines) pulls models from HF Hub, inspects local/remote model architectures, and displays reference clinical benchmarks. |
| **Visualizations (`visualization/visualize.py`)** | Stated as **"Placeholder"** in `AGENTS.md` | **100% Implemented (Production)** | `src/tb_detection_model/visualization/visualize.py` (344 lines) generates publication-grade ROC curves, PR curves, confusion matrices, multi-channel composite plots, and training histories. |
| **Clinical Operating Threshold Optimization** | Mentioned in `ROADMAP.md` Phase 4 | **BACKLOG (Not Implemented)** | `find_clinical_operating_threshold` targeting >90% sensitivity for clinical screening is planned for Phase 4; not currently in `predict_model.py`. |
| **Explainable AI (Grad-CAM, SHAP Saliency)** | Mentioned in `ROADMAP.md` Phase 4 & `architecture.md` | **BACKLOG (Not Implemented)** | Visual saliency heatmaps (Grad-CAM / SHAP) are not yet implemented in `visualize.py` or `predict_model.py`. |
| **Multi-Channel Dual Representation Storage** | `architecture.md` mentions "Dual-representation inputs (518x518 / 224x224)" | **Dynamic at Runtime (Not On-Disk)** | Preprocessing writes standard 1-channel grayscale PNGs; 3-channel composite tensors (CLAHE + High-Pass Residual + Lung Mask) are constructed dynamically by the PyTorch Dataset/DataLoader. |
| **Sphinx Documentation (`docs/`)** | Scaffold in `docs/` | **BROKEN / STALE PLACEHOLDER** | Missing `sphinx-build`, unconfigured `conf.py`, unedited cookiecutter files. |
| **AWS S3 Cloud Sync (`make sync_data_*`)** | In `Makefile` and `docs/commands.rst` | **UNCONFIGURED STUB** | Dummy bucket name `[OPTIONAL] your-bucket-for-syncing-data`. No active S3 integration. |

---

## 3. Detailed Audit of Repository Documentation Files

### 3.1 `README.md`
- **Identity & Description:** The file header still displays `project_name` with the subheader `A short description of the project.` and ends with a Cookiecutter banner. It should be replaced with the official project name: **TB Detection Model: Deep Learning & Radiomics System for Tuberculosis CXR Screening**.
- **Directory Hierarchy:** The ASCII directory tree lists legacy paths (`src/data/`, `src/features/`, `src/models/`, `src/visualization/`) and completely omits `src/tb_detection_model/` where the package actually resides.
- **Outdated Packaging Reference:** Mentions `setup.py <- makes project pip installable (pip install -e .) so src can be imported`. In reality, the project is packaged via `pyproject.toml` with `uv_build` and synchronized with `uv sync`.
- **Phantom Makefile Command:** Mentions `Makefile with commands like make data or make train`. There is no `make train` command in `Makefile`.
- **False Invalidation of Validator:** Line 107 states: *"`data validate` is discoverable but intentionally fails with an unsupported message because the existing processed-data validator is incomplete."* This is directly contradicted by `tb_detection_model/data/validate_processed.py`, which is fully implemented and operational.
- **Complete Absence of Modeling & Diagnostic Workflows:** `README.md` contains zero mention of `tb-detection-model model {train, evaluate, predict, pull, list, info, benchmark}`, `tb-detection-model repl`, `tb-detection-model status`, or `tb-detection-model wizard`. Any new user or evaluator reading `README.md` would incorrectly conclude the project is merely a basic data-preprocessing script.

### 3.2 `AGENTS.md`
- **Internal Inconsistency (Critical):**
  - Line 5 states: *"Feature extraction, model training, prediction, and visualization modules are currently placeholders."*
  - Line 321 states: *"Avoid adding model-training abstractions until a real model/data-loader contract exists."*
  - Line 324 states: *"OpenCV and NumPy are required for preprocessing. PyTorch, TensorFlow, CUDA, and GPU training are not currently part of the project dependencies."*
  - Yet lines 134–238 provide 14 detailed production commands for training DINOv2 with differential learning rates, DenseNet-121 on GPU (`--k8s-gpu`), evaluating checkpoints, running predictions, pulling Hugging Face models, and running diagnostic benchmarks.
- **Validator Contradiction:**
  - Line 137 lists `tb-detection-model data validate    explicit failure: validator is incomplete`.
  - Line 282 repeats *"`data validate` remains intentionally discoverable but fails with an actionable unsupported message..."*.
  - Line 328 repeats *"Known incomplete paths: `src/data/validate_processed.py` is intended to validate processed data but currently references undefined configuration/helpers..."*.
  - All three statements are obsolete and factually incorrect.
- **Module Hierarchy:** Under "Key Directories" (line 38), it lists `src/features/`, `src/models/`, and `src/visualization/` as placeholders and does not explain the canonical `src/tb_detection_model/` package structure.

### 3.3 `architecture.md`
- **Overall State:** `architecture.md` is well-written, modern (updated Nov 21), and reflects the real `src/tb_detection_model/` structure, radiomic extraction pipeline, and deep learning architectures.
- **Ambiguities & Clarifications Needed:**
  1. *Dual-Representation Tensor Pipeline:* Section 1 and Section 5.2 describe dual representation (CLAHE + High-pass residual + Lung mask). It must be clarified that on-disk files in `data/processed/` are single-channel 8-bit grayscale PNGs; the 3-channel composite tensor is assembled dynamically in-memory during PyTorch data loading.
  2. *Lung Segmentation Mask Nature:* Section 3.1 describes "optional lung segmentation mask generation". Code inspection shows this is an automated intensity-thresholding and morphological contour mask (`generate_lung_mask` in `make_dataset.py`), not an external semantic segmentation deep network.
  3. *Future Backlog Separation:* Section 1 mentions explainable AI (Grad-CAM, SHAP) in clinical evaluation. It should be explicitly noted that visual XAI heatmaps are scheduled for Phase 4 implementation and are not in the current codebase.

### 3.4 `CONTRIBUTING.md`
- **Validator Disclaimer:** Line 128 and lines 282–285 repeat the false statement that `data validate` fails explicitly due to undefined helpers in `src/data/validate_processed.py`.
- **Command Inventory:** Accurately details the 14 model training/evaluation commands, REPL, wizard, and status tools.
- **Environment Instructions:** Correctly guides contributors to use `uv sync` and `.venv/bin/tb-detection-model`.

### 3.5 `RULES.md`
- Contains 7 clear, actionable rules regarding data immutability, test placement, code style enforcement (`flake8`), deterministic randomness, and documentation updates.
- **Compliance Observation:** Rule 7 states: *"Update documentation (`architecture.md`, `AGENTS.md`) whenever the pipeline, model, or data layout changes."* Historical commits that implemented modeling, radiomics, and data validation neglected to remove the old "placeholder" warnings from `AGENTS.md` and `README.md`, leading directly to the current synchronization drift.

---

## 4. Audit of Sphinx Documentation Scaffold (`docs/`)

The documentation scaffold located in `docs/` is completely detached from the project's development workflow.

### 4.1 Build Failure Analysis
Running `make -C docs html` produces:
```text
make: Entering directory '/home/.../projects/TB_Detection_Model/docs'
sphinx-build -b html -d _build/doctrees   . _build/html
make: sphinx-build: No such file or directory
make: *** [Makefile:45: html] Error 127
```
**Root Causes:**
1. `sphinx` is listed in the legacy `requirements.txt` (line 26: `Sphinx>=7.0.0`), but is completely omitted from `pyproject.toml` (neither in `dependencies` nor in `dependency-groups.dev`).
2. When the development environment is synchronized via the canonical command `uv sync`, Sphinx is never installed into `.venv`.

### 4.2 Content Stagnation
Every file in `docs/` remains in its autogenerated Cookiecutter state from September 24:
- **`docs/conf.py`:**
  - `project = u'project_name'`
  - `version = '0.1'`, `release = '0.1'`
  - `html_theme = 'default'` (Deprecated theme in modern Sphinx 7+)
  - Author string: `Your name (or your organization/company/team)`
- **`docs/index.rst`:** Contains header `project_name documentation!` and only links `getting-started` and `commands`.
- **`docs/getting-started.rst`:** Contains template instructions: *"This is where you describe how to get set up on a clean install..."*
- **`docs/commands.rst`:** Only documents `make sync_data_to_s3` and `make sync_data_from_s3` using a dummy bucket `s3://[OPTIONAL] your-bucket-for-syncing-data/`. Contains no mention of `tb-detection-model` or any real data/model commands.

---

## 5. Audit of CLI Commands & `--help` Surface Sync

All 22 CLI entry points were executed with `--help`. Every command exited cleanly with code 0.

### 5.1 CLI Command Hierarchy
```text
tb-detection-model [OPTIONS] COMMAND [ARGS]...
├── status | doctor            Inspect runtime environment, GPU, dataset splits, checkpoints, reports
├── wizard | guide             Interactive step-by-step guided workflow wizard
├── repl | shell | interactive Interactive shell with autocompletion, shortcuts, and history
├── data
│   ├── build                  Build patient-stratified preprocessed PNGs from raw ZIPs
│   ├── validate               Validate processed dataset integrity, manifest, and split leakage
│   ├── extract                LEGACY: Extract raw ZIPs into interim directories
│   └── interim                LEGACY: Sample archive members into interim directories
├── config
│   ├── init                   Create documented starter TOML configuration file
│   ├── show                   Show effective configuration with all precedence layers applied
│   └── validate               Validate configuration values before pipeline execution
└── model
    ├── train                  Train DINOv2, DenseNet121, or timm backbones on CXRs
    ├── evaluate               Evaluate checkpoint on dataset split and output metrics/reports
    ├── predict                Predict TB classification for individual CXR or batch
    ├── pull                   Download and store model checkpoint from Hugging Face Hub
    ├── list                   List local models, checkpoints, and performance benchmarks
    ├── info                   Inspect detailed architecture metadata, confusion matrix, metrics
    └── benchmark              Display clinical benchmark comparison analysis
```

### 5.2 CLI vs. Documentation Sync
- **Option Support:** Options documented in `AGENTS.md` and `CONTRIBUTING.md` for `model train` (`--freeze-backbone`, `--train-top-k`, `--lr`, `--backbone-lr`, `--k8s-gpu`, `--eval-split`, `--output-dir`, `--report-dir`) exactly match the Typer signature in `src/tb_detection_model/cli.py`.
- **Data Validate Signature:** `tb-detection-model data validate` accepts `--processed-dir` (`-d`), `--manifest` (`-m`), `--report` (`-r`), and `--json`. It does not fail; it performs a comprehensive audit.
- **Model Pull & Predict HF Integration:** Direct HF Hub integration (`--hf-model`) and `model pull` operate seamlessly as documented in `CONTRIBUTING.md`.

### 5.3 CLI Startup Latency Analysis
Every invocation of `tb-detection-model` incurs an initial latency of **~3.2 to 3.8 seconds**.
- **Cause:** `src/tb_detection_model/cli.py` has top-level imports of `torch`, `timm`, `transformers`, `torchvision.models`, and `sklearn`.
- **Impact:** Running lightweight commands such as `--help`, `--version`, `config show`, or `status` unnecessarily loads the entire deep learning stack into memory.
- **Recommendation:** Defer heavy imports of `torch`, `transformers`, and `timm` inside the specific command callbacks (`train_command`, `evaluate_command`, `predict_command`).

---

## 6. Developer Experience (DX) & Tooling Audit

### 6.1 Package Definition & Dependencies (`pyproject.toml`)
- **Build Backend:** Correctly configured using `uv_build`.
- **Undeclared Runtime Dependencies:**
  - `status.py`, `wizard.py`, and `repl.py` directly import `rich` (`from rich.console import Console`, `from rich.panel import Panel`, `from rich.table import Table`, `from rich.prompt import Confirm, Prompt`). `rich` is **not declared** in `pyproject.toml`.
  - `repl.py` directly imports `prompt_toolkit` (`from prompt_toolkit import PromptSession`, etc.). `prompt_toolkit` is **not declared** in `pyproject.toml`.
  - While these packages may currently be resolved transitively via `jupyterlab` or `typer`, leaving direct runtime dependencies out of `pyproject.toml` violates packaging best practices and will cause runtime `ImportError` if installed in a standalone environment.
- **Metadata Fields:** `description = "Add your description here"` remains unconfigured in `pyproject.toml`.

### 6.2 Legacy Artifacts
- **`setup.py`:** Still exists with `name='src'` and author placeholder. It conflicts conceptually with `pyproject.toml` and should either be retired or aligned with `tb_detection_model`.
- **`requirements.txt`:** Manually maintained and diverges from `pyproject.toml`. It includes `Sphinx`, `awscli`, and `coverage`, which are missing from `pyproject.toml`.
- **`test_environment.py`:** Contains:
  ```python
  if system_major != 3:
      raise TypeError(...)
  ```
  It does not verify `sys.version_info >= (3, 12)`, which is required by `pyproject.toml` and modern type annotations (`| None`, `list[...]`).

### 6.3 Test Suite & Linting Health
- **Pytest:** 129 out of 129 unit and integration tests passing (`129 passed in 46.48s`).
- **Flake8:** `make lint` / `.venv/bin/python -m flake8 src tests` returns **0 errors**, adhering strictly to PEP 8, the 79-character line limit, and McCabe complexity threshold <= 10.

---

## 7. Actionable Recommendations & Remediation Plan

To achieve 100% truth in documentation and a streamlined developer experience, the following staged plan is recommended:

### Phase 1: Immediate Documentation Truth Alignment (DOC-01)
1. **Rewrite `README.md`:**
   - Replace `project_name` with `TB Detection Model`.
   - Update ASCII architecture tree to feature `src/tb_detection_model/` and its subpackages.
   - Document the complete command suite: `data {build, validate}`, `model {train, evaluate, predict, list, info, benchmark}`, `config`, `status`, `wizard`, and `repl`.
   - Remove references to non-existent `make train` and legacy `setup.py`.
   - Remove false claims stating that `data validate` fails or is unsupported.
2. **Synchronize `AGENTS.md` and `CONTRIBUTING.md`:**
   - Remove contradictory statements claiming feature extraction, modeling, and validation are "placeholders" or "unsupported".
   - Update dependency notes to reflect that PyTorch, torchvision, timm, transformers, and CUDA/k8s-GPU are active core dependencies.
   - Clarify `src/tb_detection_model/` as the canonical package and `src/{data,features,models,visualization}/` as backward-compatibility shims.
3. **Clarify `architecture.md`:**
   - Clarify that on-disk preprocessed data consists of 1-channel grayscale PNGs, with 3-channel composite representations formed in PyTorch memory.
   - Explicitly tag Grad-CAM and SHAP saliency visualizations as **Phase 4 Backlog** to avoid confusion.

### Phase 2: Tooling & Dependency Hardening
1. **Declare Missing Direct Dependencies in `pyproject.toml`:**
   - Add `rich>=13.0` and `prompt-toolkit>=3.0` to `dependencies` in `pyproject.toml`.
   - Add `sphinx>=7.0` (or `mkdocs-material`) to `[dependency-groups] dev`.
   - Update `description` in `pyproject.toml`.
2. **Modernize Sphinx (`docs/`) or Migrate to MkDocs:**
   - Update `docs/conf.py` with real project name, authors, and a modern theme (e.g. `sphinx_rtd_theme` or `furo`).
   - Add autodoc configuration for `tb_detection_model`.
   - Replace `getting-started.rst` and `commands.rst` with real documentation matching the CLI `--help` outputs.
   - Add `docs` build rule to root `Makefile`:
     ```makefile
     ## Build Sphinx documentation
     docs:
     	$(PYTHON_INTERPRETER) -m sphinx -b html docs docs/_build/html
     ```
3. **Enhance `test_environment.py`:**
   - Update `test_environment.py` to check `sys.version_info >= (3, 12)` and print the detected version.

### Phase 3: Developer Experience & CLI Optimization
1. **Lazy Loading in `cli.py`:**
   - Defer imports of `torch`, `torchvision`, `timm`, and `transformers` until command execution inside `model train`, `evaluate`, `predict`, etc.
   - This will reduce CLI command startup time for `tb-detection-model --help`, `status`, `repl`, and `config` from ~3.5s to <0.2s.
2. **Retire or Synchronize Legacy Shims:**
   - Update `setup.py` to match `pyproject.toml` or remove it if pure `uv`/PEP 517 build is enforced.
   - Retire or update placeholder S3 references in `Makefile`.
