# Dashboard v2 Pre-Edit Code & Data Audit (`feat/dashboard-v2`)

**Audit Date:** 2026-12-01  
**Branch:** `feat/dashboard-v2`  
**Scope:** Complete verification of [streamlit_app.py](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/streamlit_app.py), [multi_approach_inference.py](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection/core/eval/multi_approach_inference.py), [explainability.py](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection/core/eval/explainability.py), [pdf_report.py](file:///home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/src/tb_detection/core/eval/pdf_report.py), and benchmark artifacts in `results/` **prior to any code modifications**.  
**Baseline Captures:** Saved unmodified live app screenshots of `CHNCXR_0005_0.png` (`data/processed/test/Normal/CHNCXR_0005_0.png`) at `1440px` in `docs/dashboard_v2/before_sample_tab1_1440.png` and `docs/dashboard_v2/before_sample_tab2_1440.png`.

---

## Executive Summary of `CHNCXR_0005_0.png` Failure Mode

Reproducing the exact screenshot numbers (`sha256: d8c2bc914c8e`, `518x518`, intensity `151.46 / 72.52`, ensemble TB `49.7%`, `ConvNeXt` `93.7%`, `DINOv2` `8.3%`, `StyleRand` `83.3%`, `BiomedCLIP` `2.7%`, `CheX` `59.4%`) revealed **both** an input-pipeline mismatch and multiple code bugs:

1. **Preprocessed Upload vs `data/v2` Training Domain (`CHNCXR_0005_0.png`):**
   - `data/processed/test/Normal/CHNCXR_0005_0.png` (`sha256=d8c2bc914c8e`, `mean=151.46`, `std=72.52`, `phash=883d0b195d4e3cd7`) is a **legacy CLAHE-preprocessed PNG**.
   - All five Phase 1-4 checkpoints (`results/a1..a4`) were trained and evaluated on **non-CLAHE `data/v2/images/`** PNGs (`shenzhen__CHNCXR_0005_0.png`: `sha256=fb1f1091e586`, `mean=144.96`, `std=70.78`, `phash=903d0b195d4e3cd7`, Hamming distance = 2 bits).
   - Feeding legacy CLAHE pixels into `aug="none"` models (`a1_convnext`, `a2_stylerand`) caused severe OOD shifts (`ConvNeXt` raw `0.030` -> `0.999`; `StyleRand` raw `0.110` -> `0.700`).
2. **Code Defects Inside App & Inference Modules:** Detailed per A1-A12 below.

---

## Detailed Defect Audit (A1-A12)

### A1. Inference Parity — **FAIL (Critical Bugs Found)**

- **Evidence (`multi_approach_inference.py:273-305`, `500-516`; `streamlit_app.py:487-530`):**
  1. **Forced 224x224 downsampling before 518x518 ViT (`streamlit_app.py:508, 520-528`):** `execute_cached_analysis` resizes the input to `(224, 224)` (`proc_gray`) and passes `proc_gray` into `evaluate_single_approach()` for **all** models. Consequently, `a1_dinov2` (`518x518`) upsamples a lossy `224x224` buffer back to `518x518`. On `n=121` test images (up to 50/source), this produced a calibrated probability max error of **`0.847653` (84.8 pp)** (`39/121 > 1e-3`, `p95=0.3558`). When given the full-resolution array directly, `exact_ds` dropped to `7/121 > 1e-3` (`median=0.000000`, `max=0.006824`).
  2. **Wrong `a4_privileged` evaluation augmentation (`multi_approach_inference.py:509`, `282-285` vs `a4_privileged/suite.py:215-228`):** `a4_privileged` records `"augmentation": "clahe"` in `metrics.json` (reflecting training), whereas `val` and `test` datasets in `suite.py:219, 226` explicitly used **`augmentation="none"`** (`domain_technique="baseline"`). `multi_approach_inference.py:509` has no `config.resolved.toml` in `results/a4_privileged/a4_pooled_text_w05_s42/` and falls back to `metrics["augmentation"]`, erroneously applying CLAHE at inference. On `n=70` test images (`montgomery` + `shenzhen`), this caused **`70/70` errors > `1e-3`** (`median=0.129901`, `p95=0.259419`, **`max=0.334526` = 33.5 pp**!). Fixing `eval_aug="none"` reduces error to **`0/70 > 1e-3` (`max=0.000047`)**.
  3. **Forced legacy preprocessing for user uploads (`streamlit_app.py:685-691`, `511`):** Unless the user manually checks `"Image is already preprocessed (CLAHE)"`, `preprocess_xray(raw_gray, (224, 224))` runs ROI crop + median blur + CLAHE before per-model transforms (double-applying CLAHE to `a1_dinov2` and `a3_biomedclip` and breaking `aug="none"` models).
  4. **Ignored config flags (`multi_approach_inference.py:273-305`):** `_prepare_model_tensor()` ignores `domain_technique` (`intensity_std`), `use_lung_mask_crop`, and `use_tta`.
  5. **CUDA AMP (`float16`) vs CPU `float32` numerical drift (`approach_runner.py:446` vs CPU host):** `results/a1_pooled/a1_convnext_tiny_best_s44/env.json` confirms training/eval ran on GPU (`"cuda_available": true`) under `torch.amp.autocast("cuda", enabled=True)`. Running identical `ManifestSplitDataset` tensors on this CPU-only server (`torch.cuda.is_available() == False`) gives exact median parity (`0.000000`) but isolated boundary shifts > `1e-3`:
     - `a1_convnext` (`n=121`): `exact_ds_cpu_fp32` median `0.000000`, `p95=0.004106`, `max=0.017007` cal (`0.036423` raw on `montgomery__MCUCXR_0338_1`, `gt_1e-3=18/121`).
     - `a1_dinov2` (`n=121`): `exact_ds_cpu_fp32` median `0.000000`, `p95=0.001076`, `max=0.006824` cal (`gt_1e-3=7/121`).
     - `a2_stylerand` (`n=50`): `exact_ds_cpu_fp32` median `0.000126`, `p95=0.000622`, `max=0.000911` cal (`gt_1e-3=0/50`).
     - `a3_biomedclip` (`n=120`): `exact_ds_cpu_fp32` median `0.000012`, `p95=0.000713`, `max=0.012516` cal (`gt_1e-3=3/120`).
     - `a4_privileged` (`n=70`, evaluated in FP32 without CUDA AMP in `a4_privileged/suite.py:167`): `exact_ds_cpu_fp32` median `0.000016`, `max=0.000047` (`gt_1e-3=0/70`).
- **Planned Fix:** Pass full-resolution `raw_gray` directly to per-model preprocessing matching `ManifestSplitDataset` (respecting `target_size`, `eval_aug`, `domain_technique`, `use_lung_mask_crop`, `use_tta`, and `a4_privileged` `eval_aug="none"`); remove mandatory pre-224 downsampling and `preprocess_xray` distortion on v2/raw scans; detect legacy CLAHE-processed uploads by pHash/dHash & intensity diagnostics and warn explicitly; add CI test verifying `< 1e-6` exact tensor/probability parity against `ManifestSplitDataset` on 50 test images/source plus `<= 1e-3` `predictions.csv` parity on FP32 runs (`a2`/`a4`) and documented AMP FP16 residual bounds on CPU for `a1`/`a3`.

---

### A2. Ground Truth & Provenance — **FAIL (Missing)**

- **Evidence (`streamlit_app.py:658-758`, `862-894`; `data/v2/manifest.parquet`):**
  - No `Known label` input (`Unknown` / `Normal` / `TB`).
  - No SHA-256 / pHash / dHash lookup index against project splits.
  - Because no split provenance lookup exists, `CHNCXR_0005_0` does **not** warn that it belongs to:
    - **`a3_biomedclip`: `train` split** (`shenzhen__CHNCXR_0005_0` is absent from `predictions.csv`),
    - **`a1_convnext` & `a1_dinov2`: `val` split**,
    - **`a2_stylerand` & `a4_privileged`: `test` split** (true independent test only for `a2` & `a4`!).
  - No per-model or ensemble outcome badge (`Correct` / `False positive` / `False negative`), and filename pattern (`_0` / `_1`) is neither transparently surfaced nor overridable.
- **Planned Fix:** Precompute a compact non-PII manifest hash table JSON (`data/v2` hashes: SHA-256 + `phash` + `dhash` + split per representative model + source + label — zero image arrays, zero patient IDs) supporting exact & nearest-Hamming (`<= 10` bits) lookup, filename pattern hint (`"label inferred from filename pattern"`), user override (`Unknown` / `Normal` / `TB`), training/validation overlap warning (`"Image was in this model's training data; its score is not an independent test."`), and explicit `Correct` / `False positive` / `False negative` reporting. Also handle pre-CLAHE processed copy detection via `phash` (`Hamming=2` for `CHNCXR_0005_0.png`).

---

### A3. Headline Decision Logic & Wording — **FAIL (Critical Bugs Found)**

- **Evidence (`multi_approach_inference.py:448-482, 527, 625-626`; `streamlit_app.py:897-925, 944-949`):**
  - `confidence = p_cal if pred_cls == "TB" else 1.0 - p_cal` (`L527, 626`) produces nonsensical banner `"TB (49.7% Confidence)"` when ensemble TB score is `49.7%`.
  - Misleading subtitle `"Elevated Tuberculosis Probability Detected Across Consensus"` (`L899`) at `49.7%` with `2.7%` to `93.7%` spread.
  - 2-state threshold only (`Above` vs `Below`): no `Indeterminate` state for borderline scores or severe model disagreement.
  - Diffs written as `%` (`"+4.7%"`, `"+11.5%"`, `"+43.0%"`, `L412, 451, 480`) instead of `pp` (percentage points), and spread printed as `0.376` instead of `pp`.
- **Planned Fix:**
  - Replace `"Confidence"` with `"TB score (calibrated P(TB))"`.
  - Remove unsupported `"Elevated Tuberculosis Probability..."` headline.
  - Check validation data of `a5` ensembles & single models for a principled validation indeterminate band; where no single multi-approach validation ensemble owns the `0.45` cutoff (see A8), implement a documented disagreement- and validation-margin-triggered `Indeterminate` rule (`range >= 30.0 pp` or `std >= 15.0 pp`, or within validation-derived low-specificity/low-sensitivity band where applicable) and document honestly in `docs/handoffs/dashboard_v2.md` and `docs/dashboard_design.md`.
  - Standardize all probability differences and spreads to `pp` (1 decimal) and scores/cutoffs to `%` (1 decimal).

---

### A4. Votes & Per-Model Thresholds — **FAIL (Bugs Found)**

- **Evidence (`multi_approach_inference.py:439, 521-525`; `streamlit_app.py:918-921, 938-957`):**
  - `"4/5 vote TB"` includes `a1_dinov2` (`8.3%` >= Youden cutoff `8.1%`) alongside high-probability calls without showing the cutoff next to the vote or reporting how many exceed `50%`.
  - No explanation of validation-only threshold selection (`Youden's J` on each run's `val` split).
  - Measured validation specificity at `youden`: `a1_convnext` `98.6%` (`tau=50.6%`), `a1_dinov2` `97.9%` (`tau=8.1%`), `a2_stylerand` `91.4%` (`tau=40.3%`, NIH/Mont val), `a3_biomedclip` `97.1%` (`tau=7.8%`), `a4_privileged` `67.2%` (`tau=29.9%`). Both `a1_dinov2` (`8.1%`) and `a3_biomedclip` (`7.8%`) have cutoffs `< 15%`, yet no high-sensitivity flag or validation specificity is shown.
- **Planned Fix:** Show `"n/5 above own validation cutoff"` AND `"n/5 above 50.0%"`; show `(score vs cutoff)` together; document criterion + val split + val specificity at cutoff; flag cutoffs `< 15.0%` as high-sensitivity operating points with lower specificity risk + exact val specificity.

---

### A5. Anatomical Zones & Grad-CAM Text — **FAIL (Multiple Contradictions & Quadrant Defects)**

- **Evidence (`explainability.py:70-113, 139-140`; `multi_approach_inference.py:312-329, 425-427, 541-555`):**
  1. `_resolve_quadrant_info` & `_compute_quadrant_energies` (`explainability.py:70-113`) divide the **entire image** at `mid_y=h//2, mid_x=w//2` into `RUZ/RLZ/LUZ/LLZ`, including neck, shoulders, diaphragm/abdomen, borders, corners, and `"L"` markers inside lung quadrants, and assign midline pixels (`x == w//2`) to `Left`.
  2. Contradictory text in `multi_approach_inference.py:425-426`: reports **`Peak Grad-CAM` location (`LLZ`) AND `max zone mean energy LUZ=0.438`** in one sentence without distinguishing or explaining the mismatch.
  3. On `CHNCXR_0005_0`: `StyleRand` peak `(111, 47)` lies high in the neck/midline outside lung fields (labeled `RUZ`), and `BiomedCLIP` highlights the bottom image border (labeled `LLZ`).
  4. `_draw_activation_contours` (`L312-329`) includes corners/edges/`L` marker without masking or reporting outside-lung/border fractions.
  5. Coordinates `(x, y)` omit grid dimensions (`224x224` vs `518x518`) and PA orientation convention.
- **Planned Fix:** Reuse repo's anatomical lung segmenter (`segment_lung_fields` in `src/tb_detection/core/data/lung_segmentation.py`), clearly mapping **image-left (`x` smaller centroid)** -> **Patient Right (PA projection assumption)** unless L/R override is chosen, splitting each segmented lung vertically into **Upper / Middle / Lower thirds (`RU / RM / RL / LU / LM / LL`)**, plus explicit **`Outside Lung Fields`** (neck, mediastinum outside masks, subdiaphragmatic abdomen, borders/corners, markers). Compute & display inside-lung attribution fraction, outside-lung attribution fraction, and peripheral border/marker fraction per model; flag models with `< 50%` inside-lung fraction (`"Attention mostly outside the lungs"`). Define ONE peak zone & ONE highest-mean lung zone rule from the same lung-masked CAM, state `(x, y)` grid & origin (`(0,0)` top-left on `WxH`), and explain explicitly when peak vs highest-mean zone disagree.

---

### A6. Occlusion Test — **FAIL (Critical Sign & Coverage Bugs)**

- **Evidence (`multi_approach_inference.py:371-403`; `streamlit_app.py:531-541, 1001-1021`):**
  1. Only runs on `a1_convnext` (`streamlit_app.py:532`), leaving 4/5 ensemble members untested.
  2. **Sign inversion (`multi_approach_inference.py:402` vs `streamlit_app.py:1019, 1085`):** Code computes `baseline_prob - float(p_occ)`, so masking a supportive TB region returns **positive** `+11.54 pp` on an axis labeled `"Delta P(TB) When Quadrant Occluded (pp)"` while a yellow warning footnote tries to invert the axis reader's intuition (`"Positive occlusion delta shows masking that quadrant lowers P(TB)"`).
  3. **Image-quadrant slicing + uniform gray fill (`L381-392`):** Occludes raw quadrants rather than anatomical lung zones, and gives no neutral-blur vs black sensitivity check or OOD caveat.
  4. **Ignored Grad-CAM vs Occlusion contradiction (`ConvNeXt` peak `RLZ` right vs occlusion `+11.54 pp` `LLZ` left):** Zero comparison or agreement/disagreement metric.
  5. Does not state whether occluding any zone flipped the binary cutoff call.
- **Planned Fix:** Run 6-zone lung-mask occlusion across **all 5 models** using Gaussian-blurred / local-mean neutral fill (with caching & progress bar), plus a black-patch sensitivity comparison reported whenever difference > `2.0 pp`. Enforce strict **`delta = P(masked) - P(original)` in `pp`** so negative means hiding that zone lowered TB score; add explicit plain-English caption under every chart, OOD caveat, cutoff-flip check, and Spearman rank / top-zone agreement badge (`Agree` / `Disagree`). Remove unsupported `"confirm focus on lung tissue"` claims.

---

### A7. Calibration — **FAIL (Missing Diagram, Missing `T* < 1` & Cross-Site Warnings)**

- **Evidence (`multi_approach_inference.py:518-520`; `streamlit_app.py:1091-1120`; `results/*/metrics.json` & `calibration.json`):**
  - 3/5 models have `T* < 1.0` (`a2_stylerand: 0.526`, `a3_biomedclip: 0.706`, `a4_privileged: 0.727`), sharpening probabilities.
  - `a2_stylerand` (`loso_shenzhen`) fitted `T* = 0.526` on NIH+Montgomery validation data and **degraded calibration on unseen Shenzhen**: ECE worsened from **`0.1273 -> 0.1786`** (+5.1 pp) and Brier from `0.1894 -> 0.2111`.
  - No reliability diagram or ECE before/after view exists in `streamlit_app.py`.
- **Planned Fix:** Add dedicated **Calibration & Thresholds** tab displaying saved 10-bin reliability diagrams (`calibration.json` before/after + Brier + ECE per model), explicit warnings on every model with `T* < 1.0` and/or cross-site `T*` fit (`a2_stylerand` worsened ECE on unseen Shenzhen), without altering `T*`.

---

### A8. Ensemble Weights & Missing Ensemble Performance — **FAIL (Unverified Weights & Missing Metrics)**

- **Evidence (`multi_approach_inference.py:144, 167, 194, 221, 244`; `streamlit_app.py:74`; `results/a5_ensemble/`):**
  - UI ensemble combines `25% / 22% / 18% / 20% / 15%` with cutoff `0.45`, neither of which appears in any `results/a5_ensemble/*/member_weights.json` or `metrics.json`.
  - `results/a5_ensemble` contains **23 validated runs** (`E1..E6`, `pooled` & `loso_*`), e.g. `a5_pooled_E2_weighted_avg_s42` (`SLSQP` validation weights `0.6903 / 0.1630 / 0.0917 / 0.0550`, `acc=97.85%`, `AUC=0.9979`), `a5_loso_shenzhen_E1_simple_avg_s42` (`acc=67.22%`, `AUC=0.7085`), `a5_loso_shenzhen_E2_weighted_avg_s42` (`acc=65.26%`, `AUC=0.7103`), `a5_loso_montgomery_E6_diverse_technique_s42` (`acc=81.16%`, `AUC=0.9110`).
  - None of A5's pooled or LOSO accuracy, sensitivity, specificity, AUC, or CIs appear in the Streamlit UI, nor is it disclosed that two lower-generalization members (`a2` 72.7% unseen acc, `a4` 78.3% subset acc) hold `18% + 15% = 33%` heuristic weight.
- **Planned Fix:** Display complete **A5 Ensemble Pooled + LOSO performance** (`n scans`, `n patients`, acc, sens, spec, AUC + 95% patient bootstrap CI from `results_index.json`) in the Performance tab; disclose plainly in the UI & `docs/handoffs/dashboard_v2.md` that the live 5-model UI weights (`25/22/18/20/15`) and `0.45` cutoff are heuristic prototype defaults (not validated jointly as a single A5 run); add `"What if the ensemble were different"` expander recomputing **this case** under equal weights (`20% x 5`), without LOSO/Privileged, and median of the 5 models without altering the official headline output.

---

### A9. Performance Numbers Shown to Users — **FAIL (Conflated & Optimistic Selection Undisclosed)**

- **Evidence (`streamlit_app.py:1115-1118`; `results/a1_pooled/summary.json`; `multi_approach_inference.py:140-243`):**
  - Mixed pooled accuracy (`98.30%`) and LOSO accuracy (`72.66%`) into single prose/notes; omitted patient counts (`n_patients`), sensitivity, specificity, 95% CIs, and per-source breakdown for `montgomery` (`n=20-21`), `shenzhen` (`n=94-95`), and `nih` (`n=1,000`).
  - `a1_convnext_tiny_best_s44` (`98.30%`, Shenzhen `88.30%`) had **`val_auc=0.997428`**, lower than `s43` (**`val_auc=0.999424`**, test `97.31%`, Shenzhen `82.11%`) and 5-seed mean `97.47% +- 0.66%`: `s44` was selected as `best_run_id` on **test metrics** (optimistic)! Meanwhile `a1_dinov2_small_best_s44` had highest **`val_auc=0.998006`** across `s42..s46`.
- **Planned Fix:** Build two strictly separated tables (`Pooled-Site Test (Confounded Risk)` vs `Unseen-Site LOSO Generalization`), showing `n scans`, `n patients`, accuracy, sensitivity, specificity, ROC-AUC with 95% CIs, per-source breakdowns (`Montgomery`, `Shenzhen`, `NIH`), and explicit `"Best seed on test data (optimistic) vs val-selected s43 (97.3% overall, 82.1% Shenzhen)"` labels.

---

### A10. Source Confounding Check — **FAIL (Missing Quantified Proof)**

- **Evidence (`data/v2/manifest.parquet`; `pooled_s44/manifest.csv`):**
  - Direct verification of `data/v2/manifest.parquet` (`N=7,800`):
    - `hospital='belarus'` (merged under `source='nih'`): `n=3,500`, **0 Normal (0.0%), 3,500 TB (100.0%)**
    - `hospital='nih'` (merged under `source='nih'`): `n=3,500`, **3,500 Normal (100.0%), 0 TB (0.0%)**
    - `hospital='montgomery'`: `n=138` (`135` patients), **80 Normal (58.0%), 58 TB (42.0%)**
    - `hospital='shenzhen'`: `n=662` (`662` patients), **326 Normal (49.2%), 336 TB (50.8%)**
  - A **hospital-identity-only baseline** (no pixels used) evaluated on `pooled_s44` test (`n=1,115`) achieves **`95.07%` accuracy (`0.9949` ROC-AUC)** solely because `hospital` (`nih` vs `belarus`) perfectly separates `7,000/7,800` scans (`source='nih'` alone appears balanced `50/50` only because both hospitals were pooled under `"nih"`).
  - Within-source clean performance drops markedly on unconfounded hospitals (`ConvNeXt`: `99.4%` NIH -> `88.3%` Shenzhen / `90.5%` Montgomery; `BiomedCLIP`: `98.5%` NIH -> `87.4%` Shenzhen / `80.0%` Montgomery).
- **Planned Fix:** Render a dedicated **Source Confounding & Shortcut Analysis** section in the Performance tab showing class balance by `source` AND underlying `hospital`, the `95.07%` acc / `0.9949` AUC hospital-only baseline beside the `98.3%` pooled headline, within-source metrics, and a plain-English explanation of pooled accuracy inflation.

---

### A11. Chart Bugs — **FAIL (Overlaps, Clipping & Misleading Threshold Line)**

- **Evidence (`streamlit_app.py:761-817, 961-1030`):**
  - `_render_prob_chart` (`L792-814`): Title (`pad=18`) collides with `legend(bbox_to_anchor=(0.5, 1.01))`; single vertical line at `0.45` across models with different cutoffs causes `DINOv2` (`8.3%`) to render red while visually left of `45%` and `CheX` (`59.4%`) right without own cutoff context.
  - `_render_xai_charts` (`L1008-1018`): Negative label `"-3.82 pp"` overlaps y-axis tick `"RUZ"` and `"+11.54 pp"` clips past the right x-limit (`"RUZ-3.82 pp"`, observed in live capture).
- **Planned Fix:** Unify all UI and PDF charts under **Matplotlib** with bundled **Source Sans 3**, explicit unit labels, colorblind-safe clinical tones (`#B42318` above cutoff, `#0F766E` below cutoff, `#B7791F` indeterminate/warning, `#1F3A5F` navy accent), per-model dot-and-cutoff-tick chart (each model's own cutoff tick + score dot + `50%` reference or ensemble cutoff on ensemble row), and padded occlusion horizontal bar charts showing `delta = P(masked) - P(original)` with zero label collisions. Heatmap colormaps restricted to perceptually uniform maps (`viridis` default, `cividis`, `magma`) with an explicit `"Relative attribution (0 to 1)"` colorbar alongside the unmodified radiograph.

---

### A12. Table & Prose Formatting Bugs — **FAIL (Horizontal Scroll, Index Leak, Truncation, Precision Mismatch)**

- **Evidence (`streamlit_app.py:938-958, 1093-1105`):**
  - Model table shows pandas index `0..4` visually (`before_sample_tab1_1440.png` / user screenshots show `Active ta` truncation under 11 columns) and exposes internal codes (`imagenet_rgb`, `otsu_nov21`, `xrv_standard`, `clip_rgb`) directly.
  - Methodology `st.dataframe` truncates every description mid-word (`"Hierarchical 7x7 depthw"`).
  - `"Raw -> T*"` formats `0.000012` as `"0.00"` (`:.2f`), contradicting `"raw 0.1%"`.
- **Planned Fix:** Plain-English columns with `hide_index=True`, tabular numerals (`font-variant-numeric: tabular-nums`), consistent `1 decimal %` (`xx.x%`), `3 decimal AUC`, `1 decimal pp`, internal identifiers moved to a `"Technical details"` expander, and Methodology replaced with structured expandable model cards (`Backbone`, `Input`, `Preprocessing`, `Pretraining data`, `Training data`, `Threshold & T* selection`, `Known limits`).

---

## Part B, C, D Verification Status

- **B (Palette, Fonts, Layout, Chrome):** Currently violates target palette (`#991B1B`/`#1E3A5F`/`#F4F6FA`), lacks local SIL OFL fonts (`Source Sans 3`, `Source Serif 4`, `IBM Plex Mono` via `.streamlit/config.toml` static serving), lacks `client.toolbarMode = "minimal"` (`Deploy` menu visible in `before_sample_tab1_1440.png`), stacks red+blue+yellow alerts, stacks 5x3 XAI image cards (`render_tab_xai:1042-1077`), lacks Case header, Performance tab, and Calibration/Thresholds tab. **To be completely redesigned.**
- **C (Engineering & Synced PDF):** `pdf_report.py` currently consumes `MultiApproachSuiteResult` (`pdf_report.py:34-37`) and recomputes strings/labels independently (`QUADRANT_NAMES`, `APPROACH_PLAIN_ROLES`, custom occlusion sign reversal). Needs single typed `CaseResult`, single checked sentence-generation module (`sentences.py`), versioned benchmark JSON generated from `results/results_index.json`, and strict DICOM PHI stripping (`dicom_handler.py`) before display/logging.
- **D (Testing & Screenshots):** `playwright==1.65.2` + headless Chromium (`159.0.8154.6`) verified working on this host; `pytest` + `AppTest` + `1440px`/`1024px` Playwright verification suite to be implemented and executed after refactor.
