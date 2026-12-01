# Architecture & Execution Decisions Log

This file records Orchestrator decisions, user answers to kickoff/open-item questions, and refactoring decisions per the Master Execution Brief (`prompt.md`).

---

## Decision 001: Orchestrator Initialization & Kickoff Hold
- **Date:** 2026-12-01
- **Status:** RESOLVED (Replaced by Decision 002)
- **Summary:** Initialized governance workspace (`docs/task_board.md`, `docs/decisions.md`, `docs/handoffs/`, `docs/requests/`, `docs/gates/`).

---

## Decision 002: Section 15.3 Kickoff Answers Verified from Project Folder & Codebase
- **Date:** 2026-12-01
- **Status:** ACCEPTED (Verified against local filesystem, `kubectl`, and repository)
- **Answers Recorded:**
  1. **Private dataset location & format:** No separate private dataset exists in `data/raw/`, `data/external/`, `/data`, or `/mnt`. `data/raw/` contains 8 public ZIP archives covering 3 sources:
     - `nih.zip` (`TB_Healthy_Classification_Dataset_new`: 3,500 NIH ChestX-ray14 Healthy `00000xxx_xxx.png` + 3,500 Belarus/NIAID TB `PxxxxC1X1.png`; 7,000 PNGs total).
     - `shenzen.zip` / `shen_663.zip` / `partitioned_dataset-20260924T170618Z-1-00{1,2}.zip` (Shenzhen Hospital `CHNCXR_*`, 662 unique images).
     - `mont_139.zip` / `Montgomary TB dataset -20260924T165801Z-1-001.zip` / `partitioned_dataset(montgomery)-20260924T171948Z-1-001.zip` (Montgomery County `MCUCXR_*`, 138 unique images).
     - **Impact:** Approach 2 LOSO rotations run over `shenzhen`, `montgomery`, and `nih` (with `loso_private` marked N/A due to absence of a separate private dataset).
  2. **Patient IDs:** Present in filenames across all 3 sources (`CHNCXR_XXXX`, `MCUCXR_XXXX`, NIH `00000xxx`, Belarus `Pxxxx`). `data/processed_hospitals/` uses `{hospital}:{patient_id}` namespacing.
  3. **Report text / structured fields:**
     - `shenzen.zip` (`shenzhen_metadata.csv`): `study_id,sex,age,findings` (662 rows).
     - `mont_139.zip` (`mont_139/montgomery_metadata1.csv`): `study_id,age,gender,findings,findings_tb` (138 rows).
     - `nih.zip`: No metadata CSV or report text inside archive.
     - **Impact:** Real structured fields cover 2 sources (Shenzhen + Montgomery), satisfying Section 9 Step 4.0 to run Approach 4 on the covered subset (`shenzhen` + `montgomery`) using templated text from real fields only (never imputed on NIH).
  4. **GPU model, count, VRAM, job time limit:**
     - Kubernetes worker `bmu-worker` (`DGXH200`) hosts 7x NVIDIA H200 GPUs partitioned via MIG (`nvidia.com/mig-1g.18gb`: 16,384 MB / ~18 GB VRAM; `mig-2g.35gb`; `mig-3g.71gb`).
     - Namespace `dgx-s-bmu-soet-240609-restricted` `ResourceQuota` (`user-quota`) allows **1 concurrent `nvidia.com/mig-1g.18gb` GPU pod** (`0/1`), `16` CPUs, `32Gi` RAM; `cli.py` pod spec requests `1` MIG 18GB slice, `4` CPUs, `16Gi` RAM, with no `activeDeadlineSeconds` timeout.
     - **Impact:** GPU queue concurrency = **1** (strictly sequential GPU training).
  5. **Scheduler & internet access:** No Slurm installed; **Kubernetes (`kubectl`)** is used for GPU pods (`--k8s-gpu`), backed by a local lock-directory queue in `core/tracking/` so concurrency stays `<= 1`. Outbound internet access is active (`HTTP/2 200` to `https://huggingface.co`).
  6. **Nov 1–23 files:** Stored in this workspace (`/home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/`), spanning commit `94dafdc` plus uncommitted/untracked working-tree code, configs, notebooks, models, and reports.
  7. **MedSigLIP / Hugging Face token:** No `HF_TOKEN` or `~/.cache/huggingface/token` is present on disk. Gated candidates requiring user terms/tokens (e.g., MedSigLIP) will be verified by the Foundation-Model Engineer and cleanly dropped/logged if gated access is unavailable without a token (per Section 8 Step 3.0 and Honesty Rule 6).
  8. **Deadlines:** Project-I academic report and viva artifacts were dated Nov 22–23, 2026; execution follows the phased gate schedule in Section 13 without an external hard stop.

---

## Decision 003: QA Tooling, Dependencies, and Multi-Module `uv_build` Layout
- **Date:** 2026-12-01
- **Status:** ACCEPTED (Verified via `uv sync`, `ruff`, `black`, `mypy`, `pytest-cov`)
- **Context:** Audit Step 0.2 identified missing `ruff`, `black`, `mypy`, `pytest-cov`, `pandas`, `pyarrow`, and `torchxrayvision` in `pyproject.toml` / `uv.lock`, and the Phase 0 target architecture requires both `tb_detection` (`tb` CLI) and backwards-compatible `tb_detection_model` (`tb-detection-model` CLI) under `src/`.
- **Decisions:**
  1. Added `pandas>=3.1.2`, `pyarrow>=26.0.1`, `torchxrayvision>=1.5.7`, and `streamlit>=1.67.0` to runtime dependencies, and `ruff>=0.17.6`, `black>=26.10.1`, `mypy>=2.4.1`, `pytest-cov>=7.1.0` to dev dependencies in `pyproject.toml` + `uv.lock`. Verified zero wheel conflicts on Python 3.13 + Torch 2.14.1+cu130 (`torchxrayvision 1.5.7` installed cleanly).
  2. Configured `[tool.uv.build-backend] module-name = ["tb_detection", "tb_detection_model"]` and removed the empty `src/__init__.py` file (which `uv_build` forbids when packaging multiple top-level packages in `src/`), while adding `pythonpath = ["."]` in `[tool.pytest.ini_options]` so legacy `src.*` and `scripts.*` test imports remain intact.
  3. Configured `[tool.ruff]`, `[tool.black]`, and `[tool.mypy]` (`files = ["src/tb_detection/core"]`) in `pyproject.toml` matching the 79-character line limit and McCabe complexity <= 10.

---

## Decision 004: Belarus `P*` Patient Parsing, Namespace Separation, and Perceptual-Hash Validator
- **Date:** 2026-12-01
- **Status:** ACCEPTED
- **Context:** `_patient_id()` previously only stripped trailing `_\d+$`, splitting multi-exam Belarus/NIAID patients (`P10193C1X2.png`, `P10193C1X3.png`) across splits (75 leaks in `processed_multisite`, 72 in `processed_hospitals/nih`, 63 in `processed_nih_mont_to_shenzhen`). Additionally, `nih.zip` pairs NIH Normal (`00000xxx`) and Belarus TB (`Pxxxx`) under one archive, and no perceptual-hash cross-split check existed.
- **Decisions:**
  1. Added `src/tb_detection/core/data/patient.py` with `BELARUS_FILENAME_REGEX = r"^(?P<patient>P\d+)C\d+X\d+$"` so all Belarus cases/exams (`C*X*`) group under `belarus:P<patient>`, separated from `nih:<8digits>`, `shenzhen:CHNCXR_*`, and `montgomery:MCUCXR_*`.
  2. In `validate.py`, `find_patient_leaks` canonicalizes `P*C*X*` in existing manifests without stripping `_\d+` off already-parsed IDs (`CHNCXR_0001`), and anonymizes patient IDs (`pt_<sha256[:12]>`) in plain-text logs and validation reports.
  3. Added vectorized dual-hash (`64-bit DCT pHash + 64-bit dHash`) clustering and cross-split detection in `src/tb_detection/core/data/dedup.py` and wired it into `validate_dataset` (`tb data validate` exits non-zero on patient or perceptual-hash cross-split leaks).
  4. Documented the `nih.zip` source-label confounder and per-source mapping in `configs/base.toml` and `docs/label_mapping.md`, and enforced `hospital` manifest emission and per-source class balance logging.

---

## Decision 005: Versioned Preprocessing Modes (`transform_mode`) and Tensor Caching
- **Date:** 2026-12-01
- **Status:** ACCEPTED
- **Context:** Unversioned mutations in `TBDataset` (`ch1[mask == 0] = 0.0` between Oct 15 and Nov 21) and `generate_lung_mask()` (`segment_lung_fields` added Nov 23) broke checkpoint reproduction for `dinov2_518` (`-6.65 pp`) and `dinov2_multisite_top4` (`-0.60 pp`). Also `ModelConfig` omitted `target_size`, and `TBDataset.__getitem__` recomputed CPU masks every epoch.
- **Decisions:**
  1. Introduced explicit versioned `transform_mode` / `mask_mode` in `src/tb_detection/core/transforms/pipeline.py` and `ModelConfig`/`TrainConfig`: `"otsu_oct15"`, `"otsu_nov21"`, `"lung_seg_v1"`, `"imagenet_rgb"`, `"xray_gray_3ch"`, and `"xrv_standard"` (`[-1024, 1024]` for TorchXRayVision).
  2. Added `target_size` to `ModelConfig` and `get_default_target_size()` / `get_normalization_stats()` helpers so backbones receive appropriate input resolutions and normalization stats.
  3. Added disk-backed `TransformCache` (`src/tb_detection/core/transforms/cache.py`) for deterministic non-augmented splits.

---

## Decision 006: Validation-Only Threshold Locking, Extended Biostatistics, and Reproducible Training
- **Date:** 2026-12-01
- **Status:** ACCEPTED
- **Context:** `predict_model.py`, `evaluate_hospitals.py`, and ensemble scripts optimized thresholds on `test` labels, omitted PR-AUC, balanced accuracy, MCC, and `predictions.csv`, lacked patient-clustered bootstrap CIs, and `train_model.py` omitted full seeding, warmup, ViT layer-wise LR decay, `val_auc` checkpointing, and `config.resolved.toml` provenance.
- **Decisions:**
  1. Removed test-split threshold optimization from `core/eval/metrics.py` and `core/eval/hospitals.py`. `find_clinical_operating_threshold`, `search_optimal_threshold`, `ClinicalThresholdLock`, and `TemperatureScaler.fit` all enforce `assert_no_test_leakage()` (`DataLeakageError` on test splits).
  2. Added `balanced_accuracy`, `pr_auc`, `mcc`, Section 14.3 `predictions.csv` (`save_predictions_csv`, `recompute_metrics_from_predictions`), and `compute_patient_bootstrap_ci` (cluster-resampling by patient).
  3. Added `set_deterministic_seed()`, `seed_worker()`, `make_generator()`, per-sample deterministic `np.random.default_rng` augmentation in `TBDataset`, `SequentialLR` linear warmup + cosine annealing, optional ViT layer-wise LR decay (`layer_decay`), `val_auc` checkpointing, epoch-level `last_checkpoint.pt` resume, and `config.resolved.toml` + `env.json` + `status.json` provenance.
  4. Updated `tests/test_tta.py` to write evaluation artifacts to `tmp_path` instead of mutating `reports/`.

---

## Decision 007: Target `src/tb_detection/core/` Package, `tb` CLI, and Compatibility Shims
- **Date:** 2026-12-01
- **Status:** ACCEPTED
- **Context:** Master Brief Section 3 specifies `src/tb_detection/{core,approaches}/` and the `tb` CLI, while Step 0.3 requires preserving `tb-detection-model` compatibility, fixing `tb_detection_model.models.__init__` shadowing `train_model`, and removing hardcoded `/home/dgx-s-bmu-soet-240609` paths.
- **Decisions:**
  1. Implemented `src/tb_detection/core/{config.py,data/,transforms/,models/,train/,eval/,tracking/}`, `src/tb_detection/approaches/{a1_pooled..a5_ensemble}/` stubs, and `src/tb_detection/cli.py` (`tb` console script with lazy imports).
  2. Converted `src/tb_detection_model/` data/model modules into thin compatibility shims re-exporting from `tb_detection.core`, and removed the `train_model` function export from `src/tb_detection_model/models/__init__.py` so `tb_detection_model.models.train_model` always resolves to the module.
  3. Replaced hardcoded `/home/dgx-s-bmu-soet-240609` paths and namespaces in `src/tb_detection_model/cli.py` and `scripts/launch_eval_k8s.py` with `TB_K8S_NAMESPACE`, `TB_WORKSPACE`, `HOME`, and `HF_HOME` environment variables with `Path.cwd()`/`Path.home()` defaults.

---

## Decision 002: Section 15.3 Kickoff Answers Verified from Project Folder & Codebase
- **Date:** 2026-12-01
- **Status:** ACCEPTED (Verified against local filesystem, `kubectl`, and repository)
- **Answers Recorded:**
  1. **Private dataset location & format:** No separate private dataset exists in `data/raw/`, `data/external/`, `/data`, or `/mnt`. `data/raw/` contains 8 public ZIP archives covering 3 sources:
     - `nih.zip` (`TB_Healthy_Classification_Dataset_new`: 3,500 NIH ChestX-ray14 Healthy `00000xxx_xxx.png` + 3,500 Belarus/NIAID TB `PxxxxC1X1.png`; 7,000 PNGs total).
     - `shenzen.zip` / `shen_663.zip` / `partitioned_dataset-20260924T170618Z-1-00{1,2}.zip` (Shenzhen Hospital `CHNCXR_*`, 662 unique images).
     - `mont_139.zip` / `Montgomary TB dataset -20260924T165801Z-1-001.zip` / `partitioned_dataset(montgomery)-20260924T171948Z-1-001.zip` (Montgomery County `MCUCXR_*`, 138 unique images).
     - **Impact:** Approach 2 LOSO rotations run over `shenzhen`, `montgomery`, and `nih` (with `loso_private` marked N/A due to absence of a separate private dataset).
  2. **Patient IDs:** Present in filenames across all 3 sources (`CHNCXR_XXXX`, `MCUCXR_XXXX`, NIH `00000xxx`, Belarus `Pxxxx`). `data/processed_hospitals/` uses `{hospital}:{patient_id}` namespacing.
  3. **Report text / structured fields:**
     - `shenzen.zip` (`shenzhen_metadata.csv`): `study_id,sex,age,findings` (662 rows).
     - `mont_139.zip` (`mont_139/montgomery_metadata1.csv`): `study_id,age,gender,findings,findings_tb` (138 rows).
     - `nih.zip`: No metadata CSV or report text inside archive.
     - **Impact:** Real structured fields cover 2 sources (Shenzhen + Montgomery), satisfying Section 9 Step 4.0 to run Approach 4 on the covered subset (`shenzhen` + `montgomery`) using templated text from real fields only (never imputed on NIH).
  4. **GPU model, count, VRAM, job time limit:**
     - Kubernetes worker `bmu-worker` (`DGXH200`) hosts 7x NVIDIA H200 GPUs partitioned via MIG (`nvidia.com/mig-1g.18gb`: 16,384 MB / ~18 GB VRAM; `mig-2g.35gb`; `mig-3g.71gb`).
     - Namespace `dgx-s-bmu-soet-240609-restricted` `ResourceQuota` (`user-quota`) allows **1 concurrent `nvidia.com/mig-1g.18gb` GPU pod** (`0/1`), `16` CPUs, `32Gi` RAM; `cli.py` pod spec requests `1` MIG 18GB slice, `4` CPUs, `16Gi` RAM, with no `activeDeadlineSeconds` timeout.
     - **Impact:** GPU queue concurrency = **1** (strictly sequential GPU training).
  5. **Scheduler & internet access:** No Slurm installed; **Kubernetes (`kubectl`)** is used for GPU pods (`--k8s-gpu`), backed by a local lock-directory queue in `core/tracking/` so concurrency stays `<= 1`. Outbound internet access is active (`HTTP/2 200` to `https://huggingface.co`).
  6. **Nov 1–23 files:** Stored in this workspace (`/home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/`), spanning commit `94dafdc` plus uncommitted/untracked working-tree code, configs, notebooks, models, and reports.
  7. **MedSigLIP / Hugging Face token:** No `HF_TOKEN` or `~/.cache/huggingface/token` is present on disk. Gated candidates requiring user terms/tokens (e.g., MedSigLIP) will be verified by the Foundation-Model Engineer and cleanly dropped/logged if gated access is unavailable without a token (per Section 8 Step 3.0 and Honesty Rule 6).
  8. **Deadlines:** Project-I academic report and viva artifacts were dated Nov 22–23, 2026; execution follows the phased gate schedule in Section 13 without an external hard stop.

---

## Decision 008: Handling Worker Node `NotReady` on Final 3 Optional A2 `dinov2s` Shenzhen Variants
- **Date:** 2026-12-01
- **Status:** ACCEPTED
- **Context:** During Phase 3 (Approach 2 LOSO), 45 of 48 planned runs completed (`100%` of `xrv_dn121` across all 8 techniques x 3 rotations = `24/24`; `100%` of `convnextt` baselines = `3/3`; `100%` of `dinov2s` `montgomery` & `nih` rotations = `14/14`; `4/7` `dinov2s` `shenzhen` runs `{baseline, clahe_scanner, dann, group_dro}`). At `14:07 IST`, Kubernetes node `bmu-worker` transitioned to `NotReady` while terminating pod `tb-last3-a2-a26ddf`.
- **Decision:** Proceed to Gate 2b and Phase 6/7 CPU execution without blocking indefinitely on cluster node recovery for the 3 remaining optional `shenzhen_dinov2s_{intensity_std,linear_probe,style_rand}` runs.
- **Justification:**
  1. All 3 LOSO rotations (`shenzhen`, `montgomery`, `nih`) are completely evaluated across the strongest domain-generalizing family (`xrv_dn121`: 8/8 techniques) and across `convnextt_baseline` and core `dinov2s` adaptation methods (`baseline`, `clahe_scanner`, `dann`, `group_dro`).
  2. Approach 3 already provides an exact zero-leakage `dinov2s` Shenzhen linear probe (`a3_dinov2s_loso_shenzhen_linprobe_s42`: `0.5302` acc / `0.5419` AUC) on the identical `loso_shenzhen_s42` split.
  3. Phase 6 (`a5_ensemble`) and Phase 7 (dashboard build, auto-generated `docs/final_report.md`, README update, QA verification) are 100% CPU-based and proceed unblocked.
