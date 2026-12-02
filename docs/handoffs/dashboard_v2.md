# Dashboard v2 Handoff Report (`feat/dashboard-v2`)

**Branch:** `feat/dashboard-v2`  
**Audit Reference:** [docs/dashboard_audit.md](../dashboard_audit.md)  
**Design & Methodology Spec:** [docs/dashboard_design.md](../dashboard_design.md)  
**Baseline Captures:** `docs/dashboard_v2/before_sample_tab{1,2}_1440.png`  
**Post-Redesign Captures:** `docs/dashboard_v2/after_sample_tab{1..6}_{1440,1024}.png`, `docs/dashboard_v2/after_{clear_normal,clear_tb,qc_fail,dicom}_1440.png`

---

## 1. Before vs. After Verification on `CHNCXR_0005_0.png`

The user's sample case (`CHNCXR_0005_0.png`, `518x518`, `sha256=d8c2bc914c8e`) is the **legacy CLAHE-preprocessed derivative** (`data/processed/test/Normal/CHNCXR_0005_0.png`, `mean=151.46`, `std=72.52`), which sits out-of-distribution for `aug="none"` checkpoints trained on non-CLAHE `data/v2/images/`. The clean v2 counterpart (`data/v2/images/shenzhen/Normal/shenzhen__CHNCXR_0005_0.png`, `sha256=fb1f1091e586`, `mean=144.96`, `std=70.78`) is also shown below without altering any model weights, temperatures (`T*`), validation cutoffs, or ensemble weights.

| Metric / Property | Before (Unmodified App on `CHNCXR_0005_0.png`) | After (Fixed App on `CHNCXR_0005_0.png`, legacy CLAHE) | After (Fixed App on `shenzhen__CHNCXR_0005_0.png`, clean v2) |
| :--- | :--- | :--- | :--- |
| **Banner / Verdict State** | `TB (49.7% Confidence)` — "Elevated Tuberculosis Probability..." | `Indeterminate` (amber rule `#B7791F`, disagreement trigger) | `Below threshold` (teal rule `#0F766E`, unanimous `0/5`) |
| **Ensemble TB Score vs. Cutoff** | `49.7%` vs. `45.0%` (`+4.7%`) | `45.0%` (`44.98%`) vs. `45.0%` (`+0.0 pp`) | `10.1%` (`10.14%`) vs. `45.0%` (`-34.9 pp`) |
| **Inter-Model Votes** | `"4/5 vote TB"` (cutoff-agnostic) | `3/5` above own cutoff (`2/5` above `50.0%`) | `0/5` above own cutoff (`0/5` above `50.0%`) |
| **Score Spread / Std** | `0.376` (`2.7%` to `93.7%`) | `2.7%` to `93.7%` (`91.0 pp`, std `38.6 pp`) | `1.7%` to `22.6%` (`20.9 pp`, std `9.9 pp`) |
| **Known Label & Provenance** | Missing (no label/hash check, no split disclosure) | `Normal (manifest_match)` — `shenzhen`, `legacy_clahe` warning shown | `Normal (manifest_match)` — `shenzhen`, non-CLAHE clean v2 |
| **Split Membership Disclosed** | None | `a1` val, `a2` test, `a3` train, `a4` test | `a1` val, `a2` test, `a3` train, `a4` test |
| **Outcome vs. Known Label** | Not reported | Ensemble `Indeterminate`; models `2 correct, 3 false positive` | Ensemble `Correct`; models `5 correct, 0 false positive` |
| **ConvNeXt-Tiny (`a1_convnext`)** | `93.7%` (raw `99.9%`, `T=2.67`, `tau=0.506`, `TB`, peak `RLZ (80,112)`) | `93.66%` (`raw 99.92%`, `T*=2.67`, `cutoff 50.6%`, `False positive`, peak & mean `RM` on `224x224`, `32.1%` inside lung) | `21.94%` (`raw 3.28%`, `T*=2.67`, `cutoff 50.6%`, `Correct`, peak `Outside`, mean `LU`) |
| **DINOv2-S 518 (`a1_dinov2`)** | `8.3%` (`0.0%`/`0.1%`, `T=2.79`, `tau=0.081`, **`TB`**, `LUZ (314,231)` — distorted by 224x224 pre-resize) | **`3.53%`** (`raw 0.01%`, `T*=2.79`, `cutoff 8.1%`, **`Correct`**, peak `LM (343,245)` on `518x518`, mean `RM`, `50.7%` inside lung) | `1.67%` (`raw 0.00%`, `T*=2.79`, `cutoff 8.1%`, `Correct`, peak `LM (314,244)` on `518x518`, mean `RM`) |
| **StyleRand (`a2_stylerand`)** | `83.3%` (`tau=0.403`, `T=0.53`, `TB`, neck `(111,47)` mislabeled `RUZ`) | `83.31%` (`raw 69.97%`, `T*=0.53`, `cutoff 40.3%`, `False positive`, peak `Outside (111,47)`, mean `LU`, `21.0%` inside lung) | `1.86%` (`raw 11.06%`, `T*=0.53`, `cutoff 40.3%`, `Correct`, peak `Outside`, mean `RU`) |
| **BiomedCLIP (`a3_biomedclip`)** | `2.7%` (`tau=0.078`, `T=0.71`, `Normal`, bottom border `(167,216)` mislabeled `LLZ`) | `2.69%` (`raw 7.36%`, `T*=0.71`, `cutoff 7.8%`, `Correct`, `train` split overlap flagged, peak `Outside (167,216)`, `15.2%` inside lung) | `2.81%` (`raw 7.58%`, `T*=0.71`, `cutoff 7.8%`, `Correct`, peak `Outside`, mean `RU`) |
| **CheX Image-Only (`a4_privileged`)** | **`59.4%`** (`tau=0.299`, `T=0.73`, `TB`, wrong `eval_aug="clahe"`, self-contradictory `LLZ` peak vs `LUZ` max mean) | **`35.03%`** (`raw 38.95%`, `T*=0.73`, `cutoff 29.9%`, `False positive`, exact `eval_aug="none"`, peak & mean `LU`, `20.7%` inside lung) | `22.60%` (`raw 29.00%`, `T*=0.73`, `cutoff 29.9%`, `Correct`, peak `Outside`, mean `RU`) |
| **Occlusion Test Coverage & Sign** | ConvNeXt only; inverted sign (`baseline - occ`: `LLZ +11.54 pp` collided in chart) | **All 5 models**, 6 lung zones `RU..LL`, strict `P(masked) - P(orig)` (`ConvNeXt LL +1.12 pp` disagrees; `StyleRand LL -9.58 pp` agrees on BiomedCLIP/CheX, plus black-patch check) | **All 5 models**, 6 lung zones `RU..LL`, strict `P(masked) - P(orig)` |

---

## 2. Missing, Underivable, or Preserved External Constraints

Per task protocol, no checkpoints, thresholds, `T*` parameters, or validation weights were altered, and missing or non-derivable artifacts are neither fabricated nor hidden:

1. **Joint 5-Model Validation Probability Band (`Indeterminate` Band vs. Cutoff `45.0%`):**
   - **Status:** Marked as **"not available"** in UI and PDF.
   - **Reason:** The 5 representative checkpoints were trained under 4 distinct split files (`pooled_s44`, `loso_shenzhen_s42`, `pooled_s42`, `splits_a4/pooled_s42`) sharing **0 overlapping validation scans** (`results/results_index.json` + split manifests). Without running a new joint validation evaluation on a common split, an empirical validation sensitivity/specificity band around `45.0%` cannot be computed. The dashboard therefore triggers `Indeterminate` strictly on inter-model threshold disagreement (`0 < votes < 5`) combined with wide probability spread (`range >= 30.0 pp` or `std >= 15.0 pp`).
2. **Heuristic UI Weights (`25/22/18/20/15%`) and Cutoff (`45.0%`):**
   - **Status:** Preserved as requested; explicitly documented in UI (`Performance` tab & `"What if the ensemble were different?"` expander) and PDF as unvalidated heuristic defaults distinct from the 23 validated runs in `results/a5_ensemble/`. Notably, lower-generalization `a2_stylerand` (`72.7%` unseen Shenzhen accuracy) and `a4_privileged` (`78.3%` clean subset accuracy) account for `33.0%` of the prototype UI weight.
3. **Unseen-Site LOSO Metrics for `a1_dinov2` and `a4_privileged`:**
   - **Status:** Displayed as `"not available"` in the `Models at a glance` unseen-site accuracy column because `results/results_index.json` has LOSO runs for `a1_convnext` (`loso_nih 77.7%`), `a2_stylerand` (`loso_shenzhen 72.7%`), and `a3_biomedclip` (`loso_shenzhen 60.1%`), but none for `a1_dinov2` or `a4_privileged`.
4. **CPU-Only Runtime vs. Training GPU AMP (`float16`) Boundary Drift:**
   - **Status:** `a1_convnext`, `a1_dinov2`, and `a3_biomedclip` were originally evaluated on CUDA under `torch.amp.autocast("cuda")` (`env.json`), whereas this host runs CPU-only (`torch.cuda.is_available() == False`) FP32 inference. Preprocessing parity against `ManifestSplitDataset` is exact (`< 1e-6`, measured `0.000000000` max diff across all 5 models), FP32 models (`a2_stylerand` `max=0.000911`, `a4_privileged` `max=0.000047`) match `predictions.csv` within `<= 1e-3` on every image, and GPU AMP runs match `predictions.csv` within median `<= 1.2e-5` (worst single boundary sample `0.017007`).

---

## 3. Verification Summary

- **Lint & Type Check:** `ruff check`, `flake8 --max-line-length=79 --max-complexity=10`, and `mypy --ignore-missing-imports` pass cleanly with **0 errors** across all modified source and test files.
- **Automated Tests:**
  - `pytest -q tests/test_dashboard_v2_units.py tests/test_streamlit_app.py tests/test_pdf_and_multi_approach.py tests/test_explainability.py tests/test_app_e2e_apptest.py tests/test_inference_parity.py`: **20 passed, 0 failed, 0 skipped**.
  - Remaining repository test suite (`pytest -q --ignore=tests/test_app_e2e_apptest.py --ignore=tests/test_inference_parity.py`): **338 passed, 0 failed**.
- **Live Browser (Playwright Chromium, external requests aborted):**
  - Local fonts (`Source Sans 3`, `Source Serif 4`, `IBM Plex Mono`) verified loaded via HTTP `200` from `/app/static/fonts/*.ttf`.
  - Zero console/page errors and `0 px` horizontal overflow (`scrollWidth == innerWidth`) across all 6 tabs at both `1440x900` and `1024x768`.
  - Verified all 6 cases in Chromium: legacy CLAHE `CHNCXR_0005_0.png` (`Indeterminate`, no `"Confidence"`), clean v2 `CHNCXR_0005_0.png` (`Below threshold`, `10.1%`), clean v2 `CHNCXR_0340_1.png` (`Above threshold`, `79.4%`), QC-fail flat dark PNG (`FAIL (ERR_LOW_CONTRAST)`), and synthetic DICOM (PHI tags `PatientID` / `PatientName` stripped before display/rendering).
- **Live Server & Reproduction:**
  - Live Streamlit service on port `8502`: `.venv/bin/streamlit run streamlit_app.py --server.port 8502 --server.headless true --server.address 0.0.0.0`
  - Benchmark artifacts regenerated from `results/` without touching checkpoints: `.venv/bin/python -m tb_detection.core.eval.benchmark_artifacts`
