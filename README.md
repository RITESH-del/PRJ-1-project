project_name
==============================

A short description of the project.

Project Organization
------------

    ├── LICENSE
    ├── Makefile           <- Makefile with commands like `make data` or `make train`
    ├── README.md          <- The top-level README for developers using this project.
    ├── data
    │   ├── external       <- Data from third party sources.
    │   ├── interim        <- Intermediate data that has been transformed.
    │   ├── processed      <- The final, canonical data sets for modeling.
    │   └── raw            <- The original, immutable data dump.
    │
    ├── docs               <- A default Sphinx project; see sphinx-doc.org for details
    │
    ├── models             <- Trained and serialized models, model predictions, or model summaries
    │
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
    │                         the creator's initials, and a short `-` delimited description, e.g.
    │                         `1.0-jqp-initial-data-exploration`.
    │
    ├── references         <- Data dictionaries, manuals, and all other explanatory materials.
    │
    ├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
    │   └── figures        <- Generated graphics and figures to be used in reporting
    │
    ├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
    │                         generated with `pip freeze > requirements.txt`
    │
    ├── setup.py           <- makes project pip installable (pip install -e .) so src can be imported
    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── data           <- Scripts to download or generate data
    │   │   └── make_dataset.py
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │   └── build_features.py
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── predict_model.py
    │   │   └── train_model.py
    │   │
    │   └── visualization  <- Scripts to create exploratory and results oriented visualizations
    │       └── visualize.py
    │
    └── tox.ini            <- tox file with settings for running tox; see tox.readthedocs.io


Data preprocessing
-------------------

Install and discover the supported command interface:

```bash
uv sync
.venv/bin/tb-detection-model --help
```

Build the processed dataset with the recommended workflow:

```bash
.venv/bin/tb-detection-model data build
```

For source-segmented evaluation:

```bash
.venv/bin/tb-detection-model data build \
  --seed 42 \
  --train-archive nih.zip \
  --train-archive mont_139.zip \
  --validation-archive shenzen.zip \
  --test-archive shenzen.zip
```

The checked-in `tb-detection.toml` configures paths, seed, archive
assignments, split ratios, target size, preprocessing thresholds/options,
manifest output, and logging. Relative paths are resolved from the TOML file.
Effective precedence is built-in defaults, root `tb-detection.toml`, explicit
`--config PATH`, then explicit CLI options:

```bash
.venv/bin/tb-detection-model config show --json
.venv/bin/tb-detection-model config validate
.venv/bin/tb-detection-model data build \
  --input-dir /tmp/tb/raw \
  --output-dir /tmp/tb/processed \
  --target-size 192 192 \
  --seed 17 \
  --log-level WARNING
```

`config init` creates a documented starter file and refuses to overwrite one
unless `--force` is supplied:

```bash
.venv/bin/tb-detection-model config init --path /tmp/tb-detection.toml
```

## Five-Approach TB Benchmarking Pipeline (`tb` CLI)

> **Research Use Only:** All models, calibrations, and reports in this repository
> are strictly for research and reproducibility evaluation, not clinical diagnosis.

### Canonical Data Layout & Leak-Free Splits (`data/v2/`)
- `data/raw/` — immutable source ZIPs (`nih.zip`, `shenzen.zip`, `mont_139.zip`).
- `data/v2/manifest.parquet` — 7,800 deduplicated non-CLAHE 518x518 PNGs with patient + Montgomery longitudinal + pHash clusters in `split_group`.
- `data/v2/splits/` — leak-free `pooled_s42..s46`, `loso_shenzhen_s42`, `loso_montgomery_s42`, `loso_nih_s42` (`split_ref.json`).
- `data/v2/splits_a4/` — 800-scan Shenzhen + Montgomery covered subset for structured clinical text experiments.

### One-Command Quickstarts
```bash
# 1. Build canonical manifest and zero-leakage splits
.venv/bin/tb data manifest --raw-dir data/raw --out-dir data/v2 --scheme pooled --seed 42

# 2. Approach 1 (Pooled Upper Bound) & Approach 2 (Leave-One-Source-Out)
.venv/bin/tb train --config configs/approach1_pooled/a1_convnext_tiny_best_s44.toml
.venv/bin/tb train --config configs/approach2_loso/a2_shenzhen_xrv_dn121_dann_s42.toml

# 3. Approach 3 (Foundation Model Embedding Cache, Zero-Shot, Linear Probe, Fine-Tune)
.venv/bin/tb embed --model-tag xrv_chex --split data/v2/splits/pooled_s42/split_ref.json
.venv/bin/tb train --config configs/approach3_foundation/a3_biomedclip_loso_shenzhen_full_s42.toml

# 4. Approach 4 (Privileged Structured Demographic Supervision, Image-Only Inference)
.venv/bin/python scripts/run_p5_privileged.py

# 5. Approach 5 (Reproducible Ensembles & Stacking from Saved predictions.csv)
.venv/bin/python scripts/run_p6_ensemble.py

# 6. Dashboard, Report Generation, and Recompute Verification
.venv/bin/tb eval --run results/a1_pooled/a1_convnext_tiny_best_s44 --recompute
.venv/bin/tb dashboard build --results-dir results --dashboard-dir dashboard --export-html results/dashboard_export.html
.venv/bin/tb report --results-dir results --out docs/final_report.md --readme README.md
```

<!-- BEGIN AUTO RESULTS -->
## Auto-Generated Cross-Approach Results

> Research use only — not a diagnostic device.

| Approach | Best Run ID | Scheme | Acc (95% CI) | ROC-AUC |
| :--- | :--- | :--- | ---: | ---: |
| `a1_pooled` | `a1_convnext_tiny_best_s44` | `pooled` | 0.9830 [0.9741, 0.9901] | 0.9985 |
| `a2_loso` | `a2_montgomery_xrv_dn121_bn_adapt_s42` | `loso_montgomery` | 0.8333 [0.7728, 0.8933] | 0.9114 |
| `a3_foundation` | `a3_xrv_all_pooled_linprobe_s42` | `pooled` | 0.9578 [0.9463, 0.9689] | 0.9944 |
| `a4_privileged` | `a4_pooled_text_w05_s42` | `pooled` | 0.7826 [0.7030, 0.8516] | 0.8590 |
| `a5_ensemble` | `a5_pooled_E1_simple_avg_s42` | `pooled` | 0.9803 [0.9707, 0.9883] | 0.9984 |
<!-- END AUTO RESULTS -->

The legacy `data extract` and `data interim` commands remain available for
compatibility. `data validate` is discoverable but intentionally fails with an
unsupported message because the existing processed-data validator is
incomplete. See `AGENTS.md` and `CONTRIBUTING.md` for the full command and
configuration contract.

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
