# Project Backlog: Bugs, Technical Debt & Enhancements

## Technical Debt (TD)

### Architecture & Packaging
- **TD-ARCH-01 [Dual Module Hierarchy]:** Dual structure exists where `src/tb_detection_model/` contains canonical code, while `src/data/`, `src/features/`, `src/models/`, `src/visualization/` act as legacy shims. In wheel distributions (`uv_build`), only `tb_detection_model` is packaged, causing shims to fail if installed as a package.
- **TD-ARCH-02 [CLI Cold-Start Latency]:** `src/tb_detection_model/cli.py` (1,445 lines) eagerly imports PyTorch, Transformers, and torchvision at module top-level, causing a **9.09s cold-start latency** even for simple commands like `--help`, `--version`, or `config validate`.
- **TD-ARCH-03 [Undeclared Dependencies in pyproject.toml]:** `rich` and `prompt-toolkit` are directly imported in `status.py`, `wizard.py`, and `repl.py`, but are not declared in `pyproject.toml` (currently resolved transitively).
- **TD-ARCH-04 [Obsolete setup.py]:** `setup.py` names the package `'src'` and references legacy `setuptools`, conflicting with `pyproject.toml` which defines `tb-detection-model` built with `uv_build`.
- **TD-ARCH-05 [Configuration Decoupling]:** Inverted dependency where `config.py` imports `data.make_dataset`. Furthermore, `config show` and `config validate` only validate dataset/preprocessing sections, ignoring the `[model]` configuration section.

### Data Engineering & Radiomics
- **TD-DATA-01 [Raw Archive Redundancy]:** `data/raw/` contains **20.5 GB** of archives with triple redundancy (3 copies of Montgomery, 3 copies of Shenzhen), consuming ~10.4 GB of redundant disk space. Unconstrained globbing (`*.zip`) shifts image provenance based on filesystem scan order.
- **TD-DATA-02 [Radiomics Mask Integration Gap]:** `build_features.py` accepts anatomical lung masks, but `build_feature_table()` passes `mask=None`, causing radiomic texture features to be computed on entire letterboxed black-padded images rather than segmented lung fields.
- **TD-DATA-03 [Zero-Mask Normalization Artifact]:** In multi-channel representation, background zero-masking is subjected to global raw-CXR z-score normalization (`TRAIN_MEAN=0.505, STD=0.252`), shifting masked zero-pixels to an unnatural $-2.007$ instead of neutral baseline.

### Machine Learning & Training
- **TD-ML-01 [Reproducibility & Determinism]:** PyTorch DataLoader multiprocessing workers lack independent deterministic seeding (`worker_init_fn`), and PyTorch CUDA backend determinism flags are omitted.
- **TD-ML-02 [State-Dict Key Duplication]:** In `DenseNet121Classifier`, parameter aliasing (`self.classifier = self.densenet.classifier`) serializes duplicate weight keys to checkpoint files.
- **TD-ML-03 [Inference Resolution Awareness]:** `predict_model.py` and `predict_image` do not dynamically query model-native target resolution from checkpoint metadata (e.g. 518x518 for DINOv2 vs 224x224 for DenseNet), defaulting to global config values.
- **TD-ML-04 [K8s MIG Pod Lifecycle]:** The `--k8s-gpu` orchestrator lacks `ttlSecondsAfterFinished` and hardcodes the `mig-1g.18gb` profile without dynamic fallback or pre-termination cleanup traps.

### Evaluation & Explainable AI (XAI)
- **TD-EVAL-01 [Absence of Clinical Operating Thresholds]:** Predictions are hardcoded to a default $\tau = 0.5$ threshold, completely ignoring clinical CAD operating points (e.g., WHO triage recommendation of $\ge 90\%$ sensitivity, Youden Index). DenseNet121 achieves 70.5% ROC-AUC but reports only 32.7% sensitivity at $\tau = 0.5$ due to left-shifted probabilities.
- **TD-EVAL-02 [Missing XAI Computation Engines]:** Project documentation promises Grad-CAM, LIME, and SHAP, but `visualize.py` only implements an OpenCV color-blending utility (`plot_cam_overlay`) for pre-existing matrix arrays. No actual PyTorch Grad-CAM or SHAP extraction engine exists in code.
- **TD-EVAL-03 [Missing Calibration & PR-AUC]:** Evaluation metrics omit PR-AUC, Brier score, Expected Calibration Error (ECE), and 95% bootstrap confidence intervals essential for clinical CAD triage reporting.
- **TD-EVAL-04 [CAD Regulatory & Safety Warnings]:** Prediction and evaluation CLI outputs lack explicit CAD research disclaimers, confidence intervals, or regulatory diagnostic boundary warnings.

### QA & Test Harness
- **TD-QA-01 [Test Suite Execution Speed]:** Neural network loading tests (`test_model.py`, `test_model_loading.py`) account for 78% of test execution time. Missing `@pytest.mark.slow` categorization to allow rapid sub-second unit test cycles.
- **TD-QA-02 [Ambient Environment Dependencies]:** `test_status_real_filesystem` and `test_cli_data_validate_help_or_run` in `tests/test_cli.py` rely on the ambient project directory structure rather than temporary fixtures.
- **TD-QA-03 [CLI Command Test Gaps]:** `tb-detection-model model evaluate` and `config show` have indirect testing but lack dedicated end-to-end CLI integration test coverage.
- **TD-QA-04 [test_environment.py Obsolescence]:** Only checks `sys.version_info.major == 3`, ignoring `requires-python = ">=3.12"`.

### Documentation & Developer Experience
- **TD-DOC-01 [Contradictions in AGENTS.md & CONTRIBUTING.md]:** Legacy sections claim features/models are placeholders, `data validate` fails with unsupported message, and PyTorch is not a dependency, directly contradicting production sections that document DINOv2/DenseNet training and fully working validation.
- **TD-DOC-02 [README.md Outdated]:** Top-level `README.md` still has Cookiecutter template defaults, references non-existent `make train`, and omits all `model`, `repl`, `status`, and `wizard` commands.
- **TD-DOC-03 [Broken Sphinx Documentation Scaffold]:** `make -C docs html` fails with missing `sphinx-build`. `docs/conf.py` contains unconfigured template boilerplate.
