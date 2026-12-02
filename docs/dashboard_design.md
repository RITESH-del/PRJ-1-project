# Dashboard v2 Design & Methodology Specification (`feat/dashboard-v2`)

## 1. Visual & Typographic System

- **Color Palette (Restrained Clinical Light Mode):**
  - Primary Ink: `#1F2933`
  - Secondary Slate: `#52606D`
  - Hairlines & Table Rules: `#CBD2D9`
  - Primary Navy Accent: `#1F3A5F`
  - Background: `#FFFFFF` (Main) / `#F8FAFC` (Sidebar & subtle alternate rows)
  - Status Tokens:
    - Above threshold: `#B42318` (crimson red, used exclusively for above-cutoff states)
    - Below threshold: `#0F766E` (deep teal, used exclusively for below-cutoff states)
    - Indeterminate / Warning: `#B7791F` (amber, used for disagreement verdicts and clinical caveats)
- **Local SIL OFL Typography (Zero External CDN):**
  - UI & Tables: `Source Sans 3` (`static/fonts/SourceSans3-{Regular,SemiBold,Bold}.ttf`), `font-variant-numeric: tabular-nums`
  - Explanatory Paragraphs: `Source Serif 4` (`static/fonts/SourceSerif4-{Regular,Bold}.ttf`)
  - Technical Hashes, Coordinates & Metrics: `IBM Plex Mono` (`static/fonts/IBMPlexMono-{Regular,Medium}.ttf`)
  - Loaded strictly via Streamlit local static serving (`enableStaticServing = true`, `./app/static/fonts/*.ttf`), registered in Matplotlib (`charts.py`) and ReportLab (`pdf_report.py`).
- **Chrome & Layout Discipline:**
  - `.streamlit/config.toml` hides the Streamlit Deploy toolbar (`client.toolbarMode = "minimal"`).
  - Wide layout (`max-width: 1260px`) with at most one top verdict strip per analysis view, thin `1px` rules (`#CBD2D9`), sentence case, zero emoji, zero gradients, and identical underlying `CaseResult` objects driving UI, charts, and downloadable PDF.

---

## 2. Copy, Numeric Precision & Consistency Rules

- **Terminology:** Always use **"TB score"** defined as the temperature-calibrated probability `P(TB)` from each model; never label probability as `"Confidence"`.
- **Precision Standards:**
  - Probabilities & scores: 1 decimal percent (`xx.x%`)
  - ROC-AUC: 3 decimals (`0.xxx`)
  - Differences & spreads between probabilities: percentage points (`pp`, 1 decimal, signed `+x.x pp` / `-x.x pp` for margins & deltas)
- **Single Checked Prose Generator (`src/tb_detection/core/eval/sentences.py`):** All headline sentences, per-model reasoning strings, and outcome summaries are built from `CaseResult` fields and verified at runtime and test time via `assert_case_consistency(case)`:
  - Enforces exact equality between vote counts, above-50% counts, cutoff inequality (`calibrated_tb_prob >= active_cutoff`), signed `margin_pp`, peak-vs-mean zone flags, and `delta = P(masked) - P(original)` occlusion arithmetic.
  - Raises `ValueError` on forbidden wording (`"confidence"`, signed `%`, `"Elevated Tuberculosis Probability"`).

---

## 3. Anatomical Lung-Zone Definitions & Coordinate System (`lung_zones.py`)

- **Lung Masking:** Runs apical-preserving `segment_lung_fields` (`src/tb_detection/core/data/lung_segmentation.py`) when `0.15 <= area_fraction <= 0.55`, falling back to `_interior_thoracic_lung_mask` (interior-thorax Otsu excluding peripheral air background so hilar/lower lobes are preserved) and `compute_otsu_lung_mask`.
- **Border & Marker Masking:** Clears outer `4%` frame margins and isolated high-intensity (`>= 210`) small blobs in upper corners (`< 30%` height, lateral 25% edges) corresponding to radiopaque `L`/`R` markers.
- **L/R Orientation Convention:** Defaults to standard **PA projection** (`image-left = Patient Right`, `image-right = Patient Left`), with an explicit UI sidebar override (`Reversed / AP`).
- **7 Non-Overlapping Attribution Regions:**
  - Each segmented lung mask (`Right`, `Left`) is split evenly by its vertical pixel span `[y_min, y_max]` into 3 equal thirds:
    - **Right Lung:** `RU` (Upper), `RM` (Middle), `RL` (Lower)
    - **Left Lung:** `LU` (Upper), `LM` (Middle), `LL` (Lower)
  - **Outside Lung Fields (`Outside`):** All remaining pixels outside the bilateral lung masks (neck, shoulders, mediastinum outside lung boundaries, subdiaphragmatic abdomen, borders, corners, and `L`/`R` markers).
- **Peak vs. Highest-Mean Rules:**
  - **Peak Location:** Coordinates `(x, y)` with origin `(0, 0)` at top-left of the model's `W x H` grid (`224x224` or `518x518`), mapped directly to the region containing `(x, y)` (`RU/RM/RL/LU/LM/LL/Outside`).
  - **Highest-Mean Lung Zone:** `argmax` of mean normalized Grad-CAM activation across the 6 lung zones `RU..LL`.
  - When `peak_region != highest_mean_lung_zone`, prose states both distinct metrics and explicitly flags disagreement.
  - **Inside-Lung Fraction Flag:** Models with `< 50.0%` attribution inside the lung mask or with `peak_region == "Outside"` receive the visible badge `"Attention mostly outside lungs"`.

---

## 4. Occlusion Sensitivity & Attention-Occlusion Agreement (`multi_approach_inference.py`)

- **All-Model Perturbation:** Runs on **all 5 representative models** across all 6 lung zones (`RU..LL`) using a smooth neutral Gaussian blur fill (`kernel = max(21, int(min(h, w) * 0.21) | 1)`).
- **Sensitivity Check:** Runs parallel black-patch masking (`intensity = 0`) and reports any divergence `> 2.0 pp`.
- **Sign Convention:** Strictly computes `delta = (P(masked) - P(original)) * 100.0` in `pp`. Negative bars mean hiding that zone lowered the TB score (the region supported TB); positive bars mean hiding it increased the TB score.
- **Grad-CAM vs. Occlusion Agreement Rule:** Ranks Grad-CAM mean energies against supportive occlusion effects (`-delta_pp`) across `RU..LL` using Spearman rho. Models are marked **Agree** iff `strongest_support_zone == highest_mean_lung_zone` OR (`spearman >= 0.40` AND `strongest_delta_pp <= -0.5 pp`), otherwise **Disagree**.
- **Limitation & Cutoff-Flip Check:** Reports whether masking any single zone flipped `(p >= active_cutoff)` and notes that occlusion produces out-of-distribution inputs and reflects statistical attribution rather than microbiological proof of disease.

---

## 5. Thresholds, Calibration & Verdict Logic

- **Per-Model Cutoffs:** Validation-only `Youden's J` thresholds read directly from each run's `metrics.json`:
  - `a1_convnext` (`50.6%`, `T*=2.67`, val spec `98.6%`)
  - `a1_dinov2` (`8.1%`, `T*=2.79`, val spec `97.9%`, `<15%` high-sensitivity flag)
  - `a2_stylerand` (`40.3%`, `T*=0.53`, val spec `91.4%` on NIH+Mont val; `T* < 1` + cross-site ECE degradation `0.127 -> 0.179`)
  - `a3_biomedclip` (`7.8%`, `T*=0.71`, val spec `97.1%`, `<15%` high-sensitivity + `T* < 1` flags)
  - `a4_privileged` (`29.9%`, `T*=0.73`, val spec `67.2%`, `T* < 1` flag)
- **Three-State Verdict (`Above threshold` / `Indeterminate` / `Below threshold`):**
  - Default prototype UI ensemble uses heuristic weights (`25/22/18/20/15%`) and cutoff `45.0%` (explicitly disclosed alongside validated A5 runs in the UI Performance tab and `"What if the ensemble were different?"` expander).
  - **Indeterminate Rule:** Triggered whenever models **disagree on cutoff calls** (`0 < votes < 5`) **and** score spread meets `range >= 30.0 pp` or `std >= 15.0 pp`. Unanimous threshold agreement (`0/5` or `5/5`) yields `Below threshold` or `Above threshold` even when `a4_privileged`'s compressed scale (`0.13-0.63`) spans a wide raw range.
  - **Missing Joint Validation Probability Band:** A joint validation `[tau_lo, tau_hi]` sensitivity/specificity band around `45.0%` is NOT fabricated because `0` validation scans overlap across the 4 underlying split assignments (`pooled_s44`, `loso_shenzhen_s42`, `pooled_s42`, `splits_a4/pooled_s42`), as logged in `docs/handoffs/dashboard_v2.md`.
