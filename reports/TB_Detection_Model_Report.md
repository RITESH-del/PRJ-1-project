# TB Detection Model: Project Report

Report date: 2026-11-21. Based on inspection of the working tree on branch `main` (with many uncommitted changes), a full test run, a flake8 run, and the existing reports under `reports/`. No source files were modified.

> **Disclaimer:** this is a research prototype. Nothing here is a validated diagnostic device.

---

## 1. Purpose

A Python project for binary tuberculosis (TB vs Normal) classification of chest X-rays. It covers:

1. Building a patient-grouped, deterministically split, preprocessed PNG dataset from raw ZIP archives (NIH ChestX-ray14, Montgomery, Shenzhen).
2. Training and comparing classifiers (DINOv2-small ViT with several fine-tuning depths, DenseNet121, any `timm` backbone).
3. Evaluating, predicting and inspecting models through one Typer CLI (`tb-detection-model`), with an interactive REPL, a status/doctor command and a guided wizard.

`AGENTS.md` still says feature extraction, training, prediction and visualization are placeholders and that PyTorch is not a dependency. That is stale: those modules are now implemented (about 10.8k lines of Python in total), and `pyproject.toml` lists torch, torchvision, timm and transformers.

## 2. Architecture and data flow

```text
data/raw/*.zip
   -> tb_detection_model.data.make_dataset   (scan, validate, dedupe, patient grouping, split, preprocess)
   -> data/processed/{train,val,test}/{TB,Normal}/*.png  + manifest.csv
   -> models.train_model   (DINOv2 / DenseNet121 / timm; AMP, early stopping, differential LR)
   -> models/<run>/ (best_model.pt, final_model.pt, config.json, model.safetensors|model.pt)
   -> models.predict_model / evaluate -> reports/<run>/ (metrics JSON, markdown report)
```

Layers:

- **CLI layer** (`cli.py`, 1445 lines): Typer command tree. `repl.py` (prompt-toolkit shell with completion), `wizard.py` and `status.py` are built on top of it.
- **Config layer** (`config.py`): typed dataclasses loaded from TOML. Precedence is built-in defaults, then `tb-detection.toml`, then `--config PATH`, then CLI options. Cross-field validation covers positive sizes, ratios summing to 1, archive assignments and preprocessing ranges.
- **Data layer** (`data/make_dataset.py`, 1201 lines): the dataset builder.
  - It dedupes images and groups them by patient (SHA-256 namespace hashing).
  - It splits deterministically and stratifies by label.
  - Preprocessing: grayscale, ROI crop, resize with padding, optional bilateral filter, CLAHE (clip 1.5, tile 16x16), written as uint8 PNG.
  - Fixed normalization constants `TRAIN_MEAN=0.61313236` and `TRAIN_STD=0.25896055`, applied at load time via `normalize_xray()`.
- **Model layer** (`models/`):
  - `train_model.py`: `TBDataset`, `DenseNet121Classifier`, `TimmClassifier`, DINOv2 partial unfreezing, class weights, early stopping, AMP, optional Kubernetes GPU scheduling (`--k8s-gpu`).
  - `predict_model.py`: inference from a local checkpoint or a Hugging Face model.
  - `metadata.py`: model listing, `info` and benchmark tables.
- **Supporting modules:** `features/build_features.py`, `visualization/visualize.py`, `data/validate_processed.py`.
- **Legacy compatibility:** `src/data/*`, `src/features`, `src/visualization` and `src/models` are the old cookiecutter-style paths. `src/data/make_dataset.py` preserves the legacy script path. `extract.py` and `create_interim.py` should not be used for the current pipeline.

## 3. Important files

| Path | Role |
| --- | --- |
| `src/tb_detection_model/cli.py` | Command tree: `data`, `model`, `config`, `repl`, `status`, `wizard` |
| `src/tb_detection_model/config.py` | TOML loading, precedence, validation |
| `src/tb_detection_model/data/make_dataset.py` | Dataset builder (source of truth) |
| `src/tb_detection_model/data/validate_processed.py` | Processed-data validator (now works, see Issues) |
| `src/tb_detection_model/models/train_model.py` | Training loop and model builders |
| `src/tb_detection_model/models/predict_model.py` | Evaluation and inference |
| `src/tb_detection_model/models/metadata.py` | Model registry, info, benchmarks |
| `tb-detection.toml` | Checked-in example config (dataset, preprocessing, logging, model) |
| `pyproject.toml`, `uv.lock` | Package metadata, dependencies, `uv_build` backend |
| `tests/` | 10 test files, 129 tests |
| `reports/model_comparison_report.md` | Existing comparison of the four trained configurations |
| `project-management/` | Brief, roadmap, backlog, decisions, risk register (`RISKS.md`), task board |
| `AGENTS.md`, `RULES.md`, `CONTRIBUTING.md`, `architecture.md` | Contributor rules (partly stale, see Issues) |
| `notebooks/01_data_exploration.ipynb`, `02_data_preprocessing.ipynb` | Exploration and the preprocessing reference |
| `.agents/skills/` | Agent skill definitions (tooling, not project code) |

## 4. Setup

Requirements: Python 3.12 or newer (`.python-version` pins 3.13) and `uv`.

```bash
uv sync                                  # creates .venv from uv.lock
.venv/bin/tb-detection-model --help
.venv/bin/tb-detection-model status      # environment, GPU, dataset, models
```

The pip fallback is `make requirements`. `requirements.txt` is not identical to `pyproject.toml`.

Put the source ZIPs in `data/raw/` (treat as immutable). Currently present, about 20 GB:

- `nih.zip`, `mont_139.zip`, `shenzen.zip`, `shen_663.zip`;
- several Google-Drive-style duplicates: `Montgomary TB dataset-...zip`, `partitioned_dataset-...-001/-002.zip`, `partitioned_dataset(montgomery)-...zip`.

## 5. How to run

Build the dataset (source-segmented, as used for the existing results):

```bash
.venv/bin/tb-detection-model data build \
  --seed 42 \
  --train-archive nih.zip --train-archive mont_139.zip \
  --validation-archive shenzen.zip --test-archive shenzen.zip
```

The target size comes from `tb-detection.toml` (518x518). The legacy default of 224x224 in the docs does not match the current processed data. Config helpers:

```bash
.venv/bin/tb-detection-model config init | show --json | validate
```

Train, evaluate, predict:

```bash
# DINOv2, fine-tune last 2 blocks, differential LR (best validated config)
.venv/bin/tb-detection-model model train --k8s-gpu --train-top-k 2 --epochs 4 \
  --batch-size 64 --lr 5e-4 --backbone-lr 5e-5 --patience 3 --eval-split val \
  --output-dir models/dinov2_top2 --report-dir reports/dinov2_top2

.venv/bin/tb-detection-model model evaluate --model-path models/dinov2_top2 --split test --report-dir reports/dinov2_top2
.venv/bin/tb-detection-model model predict --image data/processed/test/Normal/<file>.png --model-path models/dinov2_top2 --json
.venv/bin/tb-detection-model model list | info <name> | benchmark | pull <hf-id>
```

`.venv/bin/tb-detection-model repl` and `... wizard` give interactive access to the same commands.

## 6. Testing and QA

```bash
.venv/bin/python -m pytest -q        # 129 passed in about 48 s (run during this inspection)
.venv/bin/python -m flake8 src tests # 0 findings (run during this inspection)
make lint
```

Tests use temporary ZIP fixtures and cover dataset generation (patient grouping, source-specific archives), the CLI, REPL, status, wizard, config, model loading and training, features, visualization and the validator. There is no CI workflow and no coverage threshold. `tox.ini` only holds flake8 settings.

Note: `.venv/bin/tb-detection-model data validate` now runs the validator and reports "7800 images verified across all splits". It writes `reports/data_validation.txt` as a side effect. That file was created during this inspection and removed afterwards.

## 7. Dataset details

Processed output (`data/processed/manifest.csv`, columns `filename,label,split,patient_id,source`; 7,800 images; about 993 MB). I checked the counts directly from the manifest.

| Split | Normal | TB | Total | Source |
| --- | --- | --- | --- | --- |
| train | 3,580 | 3,558 | 7,138 | NIH (7,000) + Montgomery (138), per the comparison report |
| val | 163 | 168 | 331 | Shenzhen, patient-grouped half |
| test | 163 | 168 | 331 | Shenzhen, patient-grouped half |

- Images are 518x518, uint8, single channel (checked on a sample file).
- The label directories are `TB` and `Normal`.
- Evaluation is source-shifted. Training data is NIH plus Montgomery and evaluation data is Shenzhen, so the numbers measure cross-hospital generalization and are lower than an in-distribution split would give.
- Raw data is 20 GB, including duplicated Montgomery and Shenzhen archives. Generated data and `models/` (1.9 GB) are large and must not be committed.

## 8. Models and results

Trained runs under `models/`: `dinov2`, `dinov2_518`, `dinov2_frozen`, `dinov2_top2`, `dinov2_top4`, `densenet121`, `densenet121_518`. Each holds `best_model.pt`, `final_model.pt`, `config.json` and weights. The DINOv2 base is `facebook/dinov2-small` (384 hidden, 12 layers, image size 518, labels 0=Normal, 1=TB). Training uses AMP, cosine LR, gradient clipping 1.0 and early stopping. The reported hardware was an NVIDIA H200 MIG slice via Kubernetes, with about 10 s per epoch.

Held-out test results (N=331), taken from `reports/model_comparison_report.md`, which I did not re-run:

| Model | Acc | Sensitivity | Specificity | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| DenseNet121 | 58.9% | 32.7% | 85.9% | 0.447 | 0.705 |
| DINOv2 frozen | 62.5% | 47.6% | 77.9% | 0.563 | 0.714 |
| **DINOv2 top-2** (selected on val) | 62.8% | 63.7% | 62.0% | 0.635 | 0.698 |
| DINOv2 top-4 | 59.5% | 78.6% | 39.9% | 0.663 | 0.668 |

Overall performance is modest. ROC-AUC is about 0.67 to 0.71 across models, accuracy is about 60%, and no configuration gives both usable sensitivity and specificity at the default 0.5 threshold. Top-2 was chosen on validation accuracy and F1. Differences between models on 331 images are within sampling noise. For example, one more or fewer correct case moves accuracy by 0.3 points, and no confidence intervals are reported.

## 9. Issues and risks found

1. **Poor discrimination and domain shift.** AUC is under 0.72 on the test split. NIH "Normal" and "TB" labels are weak (NIH ChestX-ray14 has no TB-versus-Normal label in the usual sense, so the provenance of the 7,000 NIH-derived training labels should be verified). Shenzhen and Montgomery appear to be the only clinically confirmed TB sources. This is the likely cause of the poor transfer. It is an inference from the dataset names, not something I verified in the raw archives.
2. **Source and label confounding.** The train set mixes sources, and each source likely has its own acquisition style. A model can learn source cues instead of pathology. This is not checked anywhere. The risk register notes there are no explainability tools.
3. **Fixed 0.5 threshold.** Sensitivity of 33% to 64% is unacceptable for screening (RSK-03 in `project-management/RISKS.md`, planned). Validation-calibrated operating points are not implemented.
4. **Validation and test come from the same hospital.** Both are halves of Shenzhen, split by patient. Model selection on val therefore leaks source-specific tuning into test, and the test numbers are optimistic for new sites.
5. **Stale documentation.**
   - `AGENTS.md` and `architecture.md` describe placeholders, no PyTorch, 224x224 outputs and an unsupported `data validate`. All of that no longer matches the code.
   - The `README.md` is still the cookiecutter template (`project_name`).
   - `docs/` was deleted in the working tree, but the Makefile and `AGENTS.md` still mention `make -C docs html`.
6. **Normalization constants disagree.** The code uses mean 0.6131 and std 0.2590. `RISKS.md` (RSK-05) quotes 0.505 and 0.252. One of them is out of date, and the constants should be re-derived from the current training set.
7. **Large uncommitted churn.** `git status` shows many modified files plus deleted `docs/`, `package*.json`, `references/` and report figures, all unstaged or staged but uncommitted. The latest commit does not contain the current CLI, training and model code, so the repository history does not reflect a working state.
8. **Footprint and reproducibility.**
   - `data/raw/` holds duplicate archives (about 10 GB redundant per RSK-07).
   - Dataloader workers have no deterministic seeding (RSK-08).
   - The CLI imports torch and transformers eagerly, so start-up is slow (RSK-04, over 9 s claimed; I did not measure it).
   - There is no CI.
9. **Duplicate source trees.** The code exists under both `src/tb_detection_model/` and legacy `src/data|features|models|visualization`, which risks drift.
10. **Side effect of the validator.** `data validate` writes `reports/data_validation.txt` without being asked.

## 10. Recommended next steps

1. **Fix the data first.** Audit label provenance for the NIH-derived training images. Train on clinically confirmed TB sources only, or add TBX11K, Belarus or similar public data, and keep at least one fully held-out source for the final test.
2. **Evaluate honestly.** Use a validation split from a different site than the test split, or cross-site folds. Add bootstrap confidence intervals and calibration curves to every report.
3. **Calibrate thresholds.** Implement validation-chosen operating points (Youden's J, and a sensitivity of at least 90% mode) and report the matching specificity.
4. **Check for shortcut learning.** Add Grad-CAM or attention roll-out, and test with source-balanced sampling or source-adversarial controls.
5. **Update documentation.** Rewrite `README.md`, `AGENTS.md` and `architecture.md` to match the current code (518x518, implemented model commands, working validator). Decide whether `docs/` is gone for good and remove the stale references.
6. **Commit the current work in logical pieces** (CLI and config, models, data, tests, docs cleanup) so the history matches reality. Keep `data/` and `models/` out of git, or use DVC or Git LFS.
7. **Add CI** running pytest and flake8. Consider lazy imports to cut CLI start-up time, deterministic DataLoader seeding, and a coverage target.
8. **Tidy the repository.** Remove or catalog duplicate raw archives, retire the legacy `src/*` duplicates once nothing depends on them, and make `data validate` write its report only on request.
9. **Re-derive normalization statistics** from the current training set and align `RISKS.md`.
