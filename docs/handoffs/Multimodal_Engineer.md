# Handoff: Multimodal Engineer (Approach 4 Privileged Text)

Date: 2026-12-01  
Branch and last commit: `main` (Gate 4 verified)

## What changed
- Built `src/tb_detection/approaches/a4_privileged/suite.py`:
  - `build_a4_subset_splits()`: creates patient-grouped 800-scan subset splits under `data/v2/splits_a4/` (`pooled_s42`, `loso_shenzhen_s42`, `loso_montgomery_s42`) using only sources with real non-leaking structured attributes (`shenzhen` + `montgomery`; `nih` excluded without imputation per `docs/text_availability.md`).
  - `build_clinical_text()`: constructs factual demographic strings (`age`, `sex`) and strictly enforces word-boundary leakage rejection (`LEAKY_TOKENS`).
  - `run_privileged_experiment()` + `predict_image_only()`: aligns image features (`xrv/densenet121-res224-chex`) with `BiomedCLIP` text embeddings during training (`L_cls + lambda * cosine`), discards text encoder/projector before evaluation, and saves `image_only_checkpoint.pt`.
- Executed 11 runs across pooled & LOSO rotations + alignment-weight (`0.0, 0.1, 0.5, 1.0`), `sex_only`, `text_dropout=0.25`, and `freeze_text=False` ablations.

## Commands to reproduce
```bash
.venv/bin/python scripts/run_p5_privileged.py
```

## Result paths
- `results/a4_privileged/<run_id>/{metrics.json,predictions.csv,checkpoints/image_only_checkpoint.pt}`
- `results/a4_privileged/summary.json`

## Key findings (With-Text vs. Without-Text on identical 800-scan splits)
- **`pooled` (800 scans):** without-text **74.78% / 0.8577 AUC** -> with-text **78.26% / 0.8590 AUC** (`auc_delta = +0.0012`, 95% CI `[-0.0129, +0.0165]`, not statistically significant on AUC).
- **`loso_shenzhen` (train MC `n=138` -> test SZ `n=662`):** `auc_delta = -0.0036` (95% CI `[-0.0058, -0.0018]`).
- **`loso_montgomery` (train SZ `n=662` -> test MC `n=138`):** `auc_delta = -0.0013` (95% CI `[-0.0038, +0.0005]`).
- **Conclusion:** Factual non-leaking demographic metadata (`age`, `sex`) slightly helps pooled accuracy (`+3.48 pp`) on a 800-scan subset but does not improve unseen-hospital generalization once label-leaking `findings` fields are excluded.

## Tests run and outcome
- `test_a4_clinical_text_non_leaking_and_image_only_inference`: passed.
- QA recompute across all 11 A4 runs: `max_acc_diff = 0.000000000`.
