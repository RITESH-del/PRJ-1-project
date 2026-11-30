# Phase 0 Code Audit, Recovery & Reproduction Report

**Date:** 2026-12-01  
**Auditor:** Code Auditor Agent (`T0.1`)  
**Branches:**
- `recover/nov-work` (`0eef922`) — branched from `main` (`94dafdc`), containing 5 conventional commits recovering all Nov 1–23 source code, tests, scripts, governance docs, metrics JSONs, and markdown reports.
- `audit/phase0` — branched from `recover/nov-work` (`0eef922`), containing `docs/artifacts.md`, `docs/audit_report.md`, and `docs/handoffs/Code_Auditor.md`.

---

## 1. Executive Summary

1. **Nov 1–23 Work Recovery (`Step 0.1`):**
   - `upstream/main` (`378c77d`, Nov 1) lagged behind local `main` (`62874a4` Nov 21, `94dafdc` Nov 22) and extensive uncommitted/untracked Nov 21–24 work.
   - **Critical Discovery:** `.gitignore` line 104 previously contained `/scripts/`, which hid **17 training/evaluation/LOHO/ensemble scripts** (5,026 lines) from `git status`. `/scripts/` was removed from `.gitignore`, and `reports/**/*.npz`, `reports/**/figures/*.png`, and `reports/TB_Detection_PRJ1_Mid-Term_Report_Updated.docx` were added to `.gitignore` so binaries are not committed.
   - All 130 recovered files (26,006 insertions) were committed cleanly onto `recover/nov-work` across 5 conventional commits (`f1bd6ff`..`0eef922`), while keeping `models/`, `data/`, `.venv/`, and Dec 1 Orchestrator files out of `recover/nov-work`.
2. **Headline Reproduction Audit (`Step 0.1`):**
   - **CRITICAL FINDING — Current Code Fails Both Reproduction Bars (>0.5 pp drift):**
     - Evaluating `models/dinov2_518` on `data/processed:test` ($N=331$) with the **current** `TBDataset` + `generate_lung_mask` yields **70.09% accuracy / 0.7589 ROC-AUC** (`-6.65 pp` accuracy, `-0.0718` AUC below the recorded **76.74% / 0.8307**).
     - Evaluating `models/dinov2_multisite_top4` on `data/processed_multisite:test` ($N=1,170$) with the **current** `generate_lung_mask` yields **97.86% accuracy / 0.9988 ROC-AUC** (`-0.60 pp` accuracy below the recorded **98.46% / 0.9990**).
   - **Root Cause Proved Bit-for-Bit:** Two unversioned breaking changes in the dual-representation pipeline (`TBDataset.__getitem__` Channel 1) silently broke compatibility with previously saved checkpoints:
     1. Between Oct 15 (`31611f1`) and Nov 21 (`62874a4`), `ch1[mask == 0] = 0.0` was added (`train_model.py:257`), changing masked background pixels from `normalize_xray(0) = -2.3676` to `0.0`.
     2. On Nov 23, `segment_lung_fields(...)` (`lung_segmentation.py`) was injected into `generate_lung_mask()` (`make_dataset.py:498-512`), altering Channel 1 masks for all previously trained models.
   - When evaluated with exact historical preprocessing (Oct 15 `TBDataset` for `dinov2_518`; Nov 21 Otsu mask for `dinov2_multisite_top4` and `convnext_multisite`), **all three reproduce to 6 decimal places**: `76.74% / 0.8307`, `98.46% / 0.9990`, and `97.95% / 0.9966`.
3. **Critical Methodological & Integrity Failures (`Step 0.2`):**
   - **Patient Leakage Bug (Belarus `P*` IDs):** `_patient_id()` (`make_dataset.py:310-314`) only strips trailing `_\d+`, failing to parse Belarus/NIAID IDs (`P<patient>C<case>X<xray>`). As a result, **75 patients** leak across splits in `data/processed_multisite`, **72 patients** leak across splits in `data/processed_hospitals/nih`, and **63 patients** leak across train/val in `data/processed_nih_mont_to_shenzhen` — while `validate_dataset()` falsely reports `leaks=0`.
   - **NIH Confounder:** `data/raw/nih.zip` (`TB_Healthy_Classification_Dataset_new`) maps 3,500 NIH ChestX-ray14 scans (`00000xxx_xxx.png`) to `Normal` and 3,500 Belarus scans (`PxxxxC1X1.png`) to `TB`. In `data/processed_multisite:test`, NIH accounts for **1,036 / 1,170 (88.55%)** of test samples.
   - **Test-Set Threshold/Weight Leakage:** `predict_model.py:109-148`, `evaluate_hospitals.py:283`, `scripts/evaluate_ensemble.py:51-90`, `scripts/evaluate_tri_ensemble.py:68-124`, and `scripts/evaluate_ensemble_sota.py:84-112` optimize thresholds and ensemble weights directly on `test` labels.
   - **Test Side-Effects & Missing QA Tooling:** Running `pytest` (`tests/test_tta.py:269-284`) overwrites `reports/metrics_val.json` (producing invalid JSON `Infinity`) and `reports/figures/*_val.png`. `ruff`, `black`, `mypy`, `coverage`, and `torchxrayvision` are not installed in `.venv`.

---

## 2. Step 0.1: Recovery Inventory & Headline Reproduction

### 2.1 Recovered Artifacts (`recover/nov-work`)

| Commit | Conventional Message | Files | Summary |
| :--- | :--- | ---: | :--- |
| `f1bd6ff` | `chore: recover Nov 1-23 build config, governance docs, and .gitignore updates` | 17 | `.gitignore` (un-ignored `scripts/`, ignored `*.npz`, `figures/*.png`, 7MB `.docx`), `pyproject.toml`, `uv.lock`, `requirements.txt`, `Makefile`, `AGENTS.md`, `CONTEXT.md`, `README_STREAMLIT.md`, `project-management/` (incl. `JUDGE_RUBRIC_AND_GOVERNANCE.md`, `AGENT_REPORTS/*`) |
| `45f79e8` | `feat: recover Nov 1-23 package modules, clinical pipeline, dashboard, and Streamlit app` | 21 | Updated `cli.py`, `config.py`, `make_dataset.py`, `predict_model.py`, `train_model.py`, `metadata.py`, `repl.py`; added `dashboard.py`, `dashboard_template.html`, `dicom_handler.py`, `fda.py`, `lung_segmentation.py`, `quality_check.py`, `biostatistics.py`, `domain_adaptation.py`, `evaluate_hospitals.py`, `explainability.py`, `tta.py`, `streamlit_app.py` |
| `6194a31` | `feat: recover Nov 21-24 experiment, ensemble, and LOHO training/evaluation scripts` | 17 | All 17 scripts in `scripts/` (multi-site ensembles, `dinov2_large` eval, deconfounded LOHO, DANN+FDA LOHO, 3-fold LOHO training/summary, k8s pod launchers) |
| `d43f799` | `test: recover Nov 21-24 regression and unit test suites` | 17 | Updated `test_cli.py` and added 16 new test modules (309 total tests) |
| `0eef922` | `docs(reports): recover Nov 21-24 metrics JSONs, markdown reports, and static dashboard` | 58 | All metrics JSONs, markdown evaluation/audit reports, and `reports/dashboard/index.html` |

### 2.2 Headline Benchmark Reproduction (GPU Pod `nvidia.com/mig-1g.18gb`)

Executed dynamically on NVIDIA H200 MIG (`CUDA available: True`) against saved checkpoints and processed test splits:

| Benchmark | Checkpoint & Split | Recorded Headline | Current Code (`TBDataset` + `lung_segmentation`) | Delta (Current) | Matched Historical Pipeline | Delta (Matched) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cross-Hospital Unseen Shenzhen** ($N=331$) | `models/dinov2_518` on `data/processed:test` | **76.74%** acc / **0.8307** AUC (`CM=[[122,41],[36,132]]`) | **70.09%** acc / **0.7589** AUC (`CM=[[117,46],[53,115]]`) | **-6.65 pp** / -0.0718 | **76.7372%** acc / **0.830704** AUC (`CM=[[122,41],[36,132]]`) *(Oct 15 `TBDataset`: Otsu mask, no `ch1[mask==0]=0.0`)* | **0.00 pp** (exact) | **FAIL on current code** (reproduces only with Oct 15 code) |
| **Cross-Hospital Validation** ($N=331$) | `models/dinov2_518` on `data/processed:val` | **80.36%** acc / **0.8666** AUC (`CM=[[138,25],[40,128]]`) | — | — | **80.3625%** acc / **0.866601** AUC (`CM=[[138,25],[40,128]]`) *(Oct 15 `TBDataset`)* | **0.00 pp** (exact) | Verified |
| **Multi-Site Pooled DINOv2-Top4** ($N=1,170$) | `models/dinov2_multisite_top4` on `data/processed_multisite:test` | **98.46%** acc / **0.9990** AUC (`CM=[[578,8],[10,574]]`) | **97.86%** acc / **0.9988** AUC (`CM=[[572,14],[11,573]]`) | **-0.60 pp** / -0.0002 | **98.4615%** acc / **0.998983** AUC (`CM=[[578,8],[10,574]]`) *(Nov 21 Otsu mask + `ch1[mask==0]=0.0`)* | **0.00 pp** (exact) | **FAIL on current code** (reproduces only with Nov 21 mask) |
| **Multi-Site Pooled ConvNeXt-Tiny** ($N=1,170$) | `models/convnext_multisite` on `data/processed_multisite:test` | **97.95%** acc / **0.9966** AUC (`CM=[[579,7],[17,567]]`) | **97.86%** acc / **0.9964** AUC (`CM=[[579,7],[18,566]]`) | -0.09 pp / -0.0002 | **97.9487%** acc / **0.996628** AUC (`CM=[[579,7],[17,567]]`) *(Nov 21 Otsu mask)* | **0.00 pp** (exact) | **PASS within 0.5 pp** (exact with Nov 21 mask) |

**Missing Training Configs Finding:** None of `models/*/` save the resolved training TOML/CLI config (`TrainConfig`) alongside the checkpoint (`config.json` only stores architecture metadata). Hyperparameters (`epochs`, `lr`, `train_top_k`, `dual_representation`, mask version) cannot be reconstructed from checkpoint directories alone. Note also that `reports/MULTISITE_SOTA_REPORT.md:41` lists ConvNeXt-Tiny at 98.03% / 0.99733 (which comes from TTA horizontal-flip averaging in `scripts/evaluate_ensemble_sota.py`), whereas `reports/convnext_multisite/metrics_test.json` records 97.95% / 0.9966 (non-TTA).

---

## 3. Step 0.2: Comprehensive Audit Checklist

### 3.1 Area-by-Area Audit Matrix

| Area | Checklist Item | Status | Evidence (`file:line` & Empirical Output) |
| :--- | :--- | :--- | :--- |
| **Data leakage** | Split by patient ID | **FAIL** | `make_dataset.py:863-915` groups by `patient_key`, but Belarus TB filenames (`P10193C1X2.png`, `P10193C1X3.png`) fail patient parsing, splitting single patients across splits. |
| **Data leakage** | ID parsing correct per source | **FAIL** | `make_dataset.py:310-314` (`_patient_id`) only strips `_\d+$`. Fails on Belarus `P<patient>C<case>X<xray>` filenames (`nih.zip`). Also `make_dataset.py:317-328` (`_patient_namespace`) maps Belarus `P*` files to `"nih"` via archive fallback. |
| **Data leakage** | No patient in two splits | **FAIL** | Empirical manifest audit (`task-93`): `validate_dataset()` reported `leaks=0` on all datasets, **but** true Belarus `P`-prefix grouping shows **75 patients** across splits in `data/processed_multisite`, **72 patients** across splits in `data/processed_hospitals/nih`, and **63 patients** across train/val in `data/processed_nih_mont_to_shenzhen`. (`data/processed`: 0; `shenzhen`: 0; `montgomery`: 0). |
| **Data leakage** | No duplicate / near-duplicate images across splits (pHash) | **FAIL** | No perceptual-hash deduplication exists in `make_dataset.py` (only byte-level SHA-256 `make_dataset.py:695` and logical key `683`). Exact file SHA-256 cross-split overlap is `0` across all 5 processed datasets (`task-115`), **but** coarse 8x8 dHash produces cross-split collisions (38 in `processed`, 50 in `processed_multisite`, 52 in `processed_hospitals/nih`, 13 in `shenzhen`, 0 in `montgomery`) that are neither flagged nor clustered into same-split groups. |
| **Data leakage** | Same patient's images from different dates grouped together | **FAIL** | Multi-exam Belarus patients (`P10548C2X1`, `P10548C2X2`, `P10548C3X2`; `P10402C1X4`, `P10402C1X6`, `P10402C1X7`) are split across `train`/`val`/`test` in `processed_multisite`, `processed_hospitals/nih`, and `processed_nih_mont_to_shenzhen`. |
| **Label logic** | NIH-to-TB label mapping correct and documented | **FAIL** | `make_dataset.py:105-108,289-307` maps `Healthy`->`Normal` and `TB`->`TB` from directory names inside `nih.zip`. Inspection of `data/raw/nih.zip` proves all 3,500 `Healthy` images are NIH ChestX-ray14 (`00000xxx_xxx.png`) and all 3,500 `TB` images are Belarus TB Portal (`PxxxxC1X1.png`) — 100% source-label confounding, undocumented in `tb-detection.toml` or `make_dataset.py`. |
| **Label logic** | No class inversion | **PASS** | `train_model.py:30-31` & `predict_model.py:42-43` consistently define `LABEL_TO_ID = {"Normal": 0, "TB": 1}`, matching `config.json` `id2label`. |
| **Label logic** | Class balance logged per split and per source | **FAIL** | `make_dataset.py:1167-1168` logs aggregate `counts[split]` only, NOT per-source class balance. Furthermore, `data/processed/manifest.csv` and `data/processed_multisite/manifest.csv` lack the mandatory `hospital` column (`task-93`). |
| **Preprocessing** | Train & eval transforms differ only by augmentation | **PASS (with caveat)** | `train_model.py:228-270` applies affine/contrast/brightness only when `self.split == "train" and self.augment`. However, `train_and_eval_loho_folds.py:70-71` and `train_and_eval_deconfounded_loho.py:53-54` add horizontal flips during training without verifying anatomical safety. |
| **Preprocessing** | Normalization stats match backbone pretraining | **FAIL** | `make_dataset.py:32-33,380-393` uses fixed `TRAIN_MEAN=0.61313236`, `TRAIN_STD=0.25896055` for ALL backbones (DINOv2, ConvNeXt, DenseNet121, timm), instead of backbone-specific pretraining stats (e.g., ImageNet RGB mean/std `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` or TorchXRayVision `[-1024, 1024]`). Meanwhile `train_and_eval_loho_folds.py:158` uses `(x - 127.5) / 63.75`. |
| **Preprocessing** | Grayscale to 3-channel handling consistent | **FAIL** | `TBDataset` (`train_model.py:251-268`) defaults to `dual_representation=True` (3 heterogeneous channels: raw, lung-masked, high-pass edge), whereas `loho_folds` (`train_and_eval_loho_folds.py:160`) repeats 1 channel 3x, and `make_dataset.py:498-512` silently mutated Channel 1 on Nov 23. |
| **Preprocessing** | Resolution matches model's expected input | **FAIL** | `TBDataset` (`train_model.py:221-225`) only resizes if `self.target_size is not None`; `TrainConfig.target_size` defaults to `None` (`train_model.py:59`), and `ModelConfig` (`config.py:27-54`) omits `target_size` completely! Thus `convnext_multisite` (224px) and `densenet121_multisite` (224px) receive 518x518 images from `data/processed_multisite`. |
| **Training loop** | Validation used only for model selection & early stopping | **PASS (with flaw)** | `train_model.py:876-940` selects best checkpoint on `val_loss` (though `prompt.md` specifies `val_auc` with patience 8, and `EarlyStopping` uses `val_loss` patience 3). However, `data/processed` uses half of Shenzhen as `val` and half as `test`, leaking target-hospital selection into cross-site evaluation. |
| **Training loop** | Test set touched once per run | **FAIL** | `cli.py:878,987-991` defaults `--eval-split test` immediately after training. `scripts/evaluate_tri_ensemble.py`, `evaluate_ensemble.py`, `evaluate_ensemble_sota.py`, `find_optimal_sota_ensemble.py` repeatedly sweep weights and thresholds on `test`. |
| **Training loop** | LR schedule and warmup | **FAIL** | `train_model.py:839-841` uses `CosineAnnealingLR` stepped per-epoch with **0 warmup epochs/steps** (no linear warmup). |
| **Training loop** | Layer-wise LR decay for ViTs | **FAIL** | `train_model.py:695-737` uses a 2-group differential LR (`backbone_lr` vs `head_lr`), NOT layer-wise LR decay across transformer blocks. |
| **Training loop** | Mixed precision is correct | **PASS** | `train_model.py:626-646,674` uses `torch.amp.autocast("cuda", enabled=use_cuda)` and `torch.amp.GradScaler("cuda", enabled=use_cuda)` with `scaler.unscale_(optimizer)` before `clip_grad_norm_`. |
| **Training loop** | Gradient clipping | **PASS** | `train_model.py:634-645` clips gradients at `max_grad_norm=1.0`. |
| **Training loop** | Class imbalance handled (weighted loss or sampling) | **PASS (partial)** | `train_model.py:740-787` supports `auto_class_weights`, `pos_weight`, `class_weights`, and `FocalLoss`, but `auto_class_weights` defaults to `False` (`config.py:47`) and source-balanced sampling is absent from `train_model.py` (only ad-hoc in `train_and_eval_loho_folds.py:223-262`). |
| **Metrics** | Acc, ROC-AUC, PR-AUC, Sens, Spec, F1, MCC from saved probs | **FAIL** | `predict_model.py:72-163` (`compute_metrics`) omits **PR-AUC**, **balanced accuracy**, and **MCC**, and does **not** save per-sample `predictions.csv`! (`biostatistics.py` adds CIs/ECE/Brier, but is not wired into `predict_model.py`). |
| **Metrics** | Threshold chosen on validation only | **FAIL** | `predict_model.py:109-148` computes `youden` and `who_tpp_triage` thresholds **on `y_true, y_prob` of the evaluated split (including `test`)**. `evaluate_hospitals.py:283` (`search_optimal_threshold`), `scripts/evaluate_ensemble.py:54`, `scripts/evaluate_tri_ensemble.py:94`, and `scripts/evaluate_ensemble_sota.py:84-112` all tune thresholds/weights on `test`. (Only `biostatistics.py:220-247` `ClinicalThresholdLock` enforces `assert_no_test_leakage`). |
| **Metrics** | Confidence intervals by bootstrap over patients | **FAIL** | `biostatistics.py:265-350` computes DeLong AUROC CIs and Wilson score intervals at the **image level**, NOT patient-clustered bootstrap CIs. `predict_model.py` reports point estimates only. |
| **Reproducibility** | Seeds set everywhere | **FAIL** | `train_model.py:794-795` sets `torch.manual_seed` and `np.random.seed`, but omits `random.seed()`, `torch.cuda.manual_seed_all()`, `DataLoader(..., worker_init_fn=..., generator=...)`. `TBDataset.__getitem__` (`229-242`) calls global `np.random.uniform`, which is non-deterministic across `num_workers > 0`. |
| **Reproducibility** | Config saved with each run | **FAIL** | `train_model.py:942` saves only model architecture `config.json`, NOT the resolved training config (`config.resolved.toml`), git commit hash, package versions, or split hash. |
| **Reproducibility** | Deterministic flags documented with cost | **FAIL** | `torch.use_deterministic_algorithms` / `cudnn.deterministic` are neither set nor documented. |
| **Code quality** | Duplicated logic | **FAIL** | Legacy duplicate tree exists under `src/data/`, `src/features/`, `src/models/`, `src/visualization/` alongside `src/tb_detection_model/`. `FocalLoss` is duplicated in `train_model.py:66` and `scripts/train_and_eval_loho_folds.py:39`; `evaluate_model_tta` is duplicated across 3 scripts. |
| **Code quality** | Dead code & hard-coded paths | **FAIL** | `cli.py:505,518,527,535,544` hardcodes `/home/dgx-s-bmu-soet-240609` and namespace `dgx-s-bmu-soet-240609-restricted`. `scripts/launch_eval_k8s.py:10-11` repeats hardcoded paths. `src/tb_detection_model/models/__init__.py` exports `train_model` function, shadowing the `train_model` submodule on `import tb_detection_model.models.train_model as tm`. |
| **Code quality** | Missing type hints, missing tests, silent exceptions | **FAIL** | `scripts/` has 17 scripts failing flake8 (E501/F401/C901 complexity 28 in `eval_dinov2_large_test.py:79`). Silent `except Exception: pass` occurs in `make_dataset.py:511`, `predict_model.py:148,238,380`, `streamlit_app.py:197`. `tests/test_tta.py:269-284` mutates real `reports/` on every `pytest` run. |
| **Performance** | Dataloader bottlenecks / CPU re-decoding | **FAIL** | `TBDataset.__getitem__` (`train_model.py:215-270`) runs `cv2.imread` + `segment_lung_fields` (`generate_lung_mask`) + `compute_high_pass_residual` on CPU on every image every epoch (taking 93.6s for 331 images on 40-core CPU in `task-143`, vs 13.6s on GPU!). No tensor/mask caching in `TBDataset`. |
| **Performance** | GPU utilization | **PASS (with note)** | GPU pod runs on `nvidia.com/mig-1g.18gb` (`CUDA available: True`, `AMP` enabled, `pin_memory=True`). Cold CLI startup is slow due to top-level `torch`/`transformers` imports (`cli.py:14,17-37`; ADR-003 not implemented). |
| **Security & privacy** | Private data paths excluded by `.gitignore` | **PASS (partial)** | `.gitignore` blocks `/data/`, `/models/`, `.venv/`, `*.npz`, `*.log`, `.env`. However, no explicit `private` path pattern exists yet (add once private path is supplied), and `/scripts/` previously hid scripts. |
| **Security & privacy** | No patient identifiers in logs | **FAIL** | `make_dataset.py:687-690,1118` and `validate_processed.py:163-164` log raw `patient_id` / filenames in warning/error messages and validation reports. |

### 3.2 Empirical Verification Command Outputs

| Check | Command | Outcome | Key Numbers / Observations |
| :--- | :--- | :--- | :--- |
| **Unit & Integration Tests** | `.venv/bin/python -m pytest -q` | **PASS (with test side-effect)** | `309 passed in 170.03s (0:02:50)`. Side-effect: `tests/test_tta.py:269` overwrote `reports/metrics_val.json` (`sample_count: 4`, invalid JSON `Infinity`) and `reports/figures/*_val.png`. |
| **Flake8 Lint (`src`, `tests`)** | `.venv/bin/python -m flake8 src tests` | **PASS** | `0` findings (`tox.ini` excludes `src/data/validate_processed.py`, 79-char limit, McCabe <= 10). |
| **Flake8 Lint (`scripts`, `streamlit`)** | `.venv/bin/python -m flake8 scripts/*.py streamlit_app.py` | **FAIL** | >60 violations (`E501`, `F401`, `W293`, `E231`, `C901` complexity 28 in `scripts/eval_dinov2_large_test.py:79`). |
| **QA Tooling Availability** | Python import check in `.venv` | **FAIL** | Installed: `pytest 9.1.1`, `flake8 7.4.1`, `torch 2.14.1+cu130`, `timm 1.0.30`, `transformers 5.19.0`, `pydicom 3.0.2`, `pandas 3.1.1`, `sklearn 1.9.1`, `streamlit 1.67.0`. **Missing:** `ruff`, `black`, `mypy`, `coverage`, `torchxrayvision`. |
| **Dataset & Leakage Validator** | `validate_dataset(..., report_path=None)` + Belarus `P*` + SHA/dHash checks | **FAIL** | `data/processed`: 7,800 imgs, `leaks=0`, Belarus cross-split=0, exact SHA cross-split=0, missing `hospital` col.<br>`data/processed_multisite`: 7,800 imgs, validator says `leaks=0`, **actual Belarus `P*` cross-split leaks = 75 patients**, missing `hospital` col.<br>`data/processed_hospitals/nih`: 7,000 imgs, validator says `leaks=0`, **actual Belarus `P*` cross-split leaks = 72 patients**.<br>`data/processed_hospitals/shenzhen`: 662 imgs, 0 leaks.<br>`data/processed_hospitals/montgomery`: 138 imgs, 0 leaks.<br>`data/processed_nih_mont_to_shenzhen` & `segmented_*`: **63 Belarus `P*` cross-split leaks** (`train` vs `val`). |

---

## 4. Current Layout vs. Section 3 Target Layout

| Section 3 Target (`prompt.md`) | Current Repository State (`audit/phase0`) | Gap Assessment |
| :--- | :--- | :--- |
| `src/tb_detection/core/` (`data/`, `transforms/`, `models/`, `train/`, `eval/`, `tracking/`) | `src/tb_detection_model/` (`data/`, `models/`, `features/`, `visualization/`) + legacy `src/{data,features,models,visualization}/` | Wrong package name (`tb_detection_model` vs `tb_detection`), no `core/` vs `approaches/` split, no `tracking/` module or job lock queue, duplicate legacy `src/*/` stubs. |
| `src/tb_detection/approaches/{a1_pooled,a2_loso,a3_foundation,a4_privileged,a5_ensemble}/` | Ad-hoc scripts in `scripts/` | Not modularized into package approaches; cannot be driven from one config/CLI. |
| `tb` CLI (`tb data | train | eval | ensemble | report | dashboard`) | `tb-detection-model` (`data | model | config | repl | status | wizard | dashboard`) | Missing `tb` entry point, `tb ensemble`, `tb embed`, `tb report`, `tb queue`, `tb data validate --split`. |
| `configs/{base,approach1_pooled,...}.toml` | Single root `tb-detection.toml` | No `configs/` hierarchy or per-approach TOMLs; training scripts hardcode hyperparameters. |
| `results/<run_id>/` + `results_index.json` | `reports/<run>/` with heterogeneous JSON schemas | No unified Section 14 `metrics.json`, `predictions.csv`, `config.resolved.toml`, `status.json`, or `results_index.json`. |
| `dashboard/` (Vite/TypeScript static app) | `src/tb_detection_model/dashboard.py` + `dashboard_template.html` + `streamlit_app.py` | Basic HTML template reads `reports/` only; lacks Section 11 verification panel, per-source matrix, claim checker, and live `status.json` polling. |
| `ruff`, `black`, `mypy`, `pytest` (>=80% `core/` coverage) | `pytest` + `flake8` only | `ruff`, `black`, `mypy`, `pytest-cov`/`coverage`, `torchxrayvision` missing from `pyproject.toml` and `.venv`. |

---

## 5. Prioritized Remediation Plan for Refactor Engineer (`T0.2`)

Ordered strictly per `prompt.md` Section 4 Step 0.3 (leakage & label bugs first -> training & metrics -> structure):

1. **[P0 — Leakage & Patient Parsing]** Fix `_patient_id()` and `_patient_namespace()` in `core/data` to parse Belarus `P(?P<patient>\d+)C\d+X\d+` (grouping all `C*X*` exams of a patient together) and separate `nih` (`00000xxx`) vs `belarus` (`Pxxxx`) namespaces. Add perceptual-hash (`pHash`/`dHash`) clustering & cross-split leakage validator (`tb data validate`) that fails non-zero on patient or near-duplicate overlap. Add regression tests for Belarus multi-exam grouping.
2. **[P0 — Label & Confounder Documentation]** Enforce canonical `manifest` schema (`filename,label,split,patient_id,source,hospital` / `manifest.parquet`) across all builders, document the `nih.zip` NIH-Normal vs Belarus-TB mapping in `configs/base.toml` and `docs/`, and log per-source class balance on every build.
3. **[P0 — Preprocessing Versioning & Transform Integrity]** Decouple `generate_lung_mask` / `lung_segmentation` into explicit, versioned transform modes (so historical Otsu vs `Oct15` vs `lung_segmentation` vs standard RGB `ImageNet` normalization are never silently mutated in-place). Align normalization stats with each backbone's pretraining and always resize to `model.target_size`.
4. **[P1 — Test-Set Isolation & Metrics Contract]** Remove `find_clinical_operating_threshold(y_true, y_prob)` from test-split evaluation in `predict_model.py` and `evaluate_hospitals.py`; enforce `ClinicalThresholdLock` (val-only thresholds and ensemble weights). Add `PR-AUC`, `balanced_accuracy`, `MCC`, patient-clustered bootstrap CIs, and `predictions.csv` output.
5. **[P1 — Reproducibility & Training Loop]** Seed Python `random`, `numpy`, `torch`, CUDA, and `DataLoader` (`worker_init_fn` + `Generator`); save `config.resolved.toml`, git SHA, package versions, and split hash with every run; add linear LR warmup, layer-wise LR decay for ViTs, `val_auc` checkpointing, and epoch-level resume.
6. **[P2 — Structure, CLI, Performance & QA Tooling]** Migrate shared code into `src/tb_detection/core/`, preserve `tb-detection-model` compatibility while exposing `tb` CLI, remove hardcoded `/home/dgx-s-bmu-soet-240609` paths from `cli.py`, cache preprocessed/segmented tensors to eliminate per-epoch CPU bottleneck, fix `tests/test_tta.py` writing to `reports/`, and add `ruff`, `black`, `mypy`, `pytest-cov`, `torchxrayvision` to `pyproject.toml` and `uv.lock`.
