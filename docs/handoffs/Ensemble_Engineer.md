# Handoff: Ensemble Engineer (Approach 5 Ensembles & Stacking)

Date: 2026-12-01  
Branch and last commit: `main` (Phase 6 Gate 5 verified)

## What changed
- Executed `scripts/run_p6_ensemble.py` via `src/tb_detection/approaches/a5_ensemble/suite.py`:
  - Built 23 ensembles across 4 splits (`pooled`, `loso_shenzhen`, `loso_montgomery`, `loso_nih`):
    - **`E1_simple_avg`**: uniform mean of OOF validation probabilities.
    - **`E2_weighted_avg`**: validation-AUC/NLL temperature-softmax weighted probability blend.
    - **`E3_rank_avg`**: rank-normalized cross-model averaging + validation-fit calibration.
    - **`E4_stacking`**: out-of-fold penalized logistic-regression meta-learner on calibrated member logits/probabilities.
    - **`E5_embedding_gbdt`**: XGBoost classifier trained over concatenated L2-normalized frozen embeddings from uncontaminated caches (`xrv_chex`, `biomedclip`, `dinov2s`; contaminated `xrv_all` cache strictly excluded).
    - **`E6_diverse_technique`** *(LOSO splits)*: cross-technique blend pairing diverse domain-adaptation models from `a2_loso` (`baseline`, `intensity_std`, `bn_adapt`, etc.).
  - Computed pairwise Pearson prediction correlation & disagreement (`diversity.json`), stacking/blend weights & paired 95% bootstrap vs strongest single member (`member_weights.json`), and rebuilt `results/results_index.json`.

## Commands to reproduce
```bash
.venv/bin/python scripts/run_p6_ensemble.py
.venv/bin/tb dashboard build --results-dir results --dashboard-dir dashboard --export-html results/dashboard_export.html
```

## Result paths
- `results/a5_ensemble/<run_id>/{metrics.json,predictions.csv,member_weights.json,diversity.json}` (`23` ensemble runs)
- `results/a5_ensemble/summary.json`

## Key findings (Honesty Rules enforced)
- **Pooled Statistically Significant Gains (`paired_vs_best_single`):**
  - `a5_pooled_E4_stacking_s42`: **98.12% acc / 0.9984 ROC-AUC** (`+0.001778` AUC over `0.9967` best validation member, 95% CI `[0.000673, 0.00331]`, `significant_improvement: true`; ECE improved `0.0149 -> 0.0081`).
  - `a5_pooled_E1_simple_avg_s42`: **98.03% acc / 0.9984 ROC-AUC** (`+0.001778`, CI `[0.000662, 0.003433]`, `significant_improvement: true`).
  - `a5_pooled_E2_weighted_avg_s42`: **97.85% acc / 0.9979 ROC-AUC** (`+0.001244`, CI `[0.000159, 0.002738]`, `significant_improvement: true`).
- **Cross-Site LOSO Variance & Calibration Effects:**
  - On **Montgomery (`loso_montgomery`)**, `E6_diverse_technique` reaches **81.16% acc / 0.9110 ROC-AUC** (`intensity_std` + `bn_adapt`), while cross-family `E2` reaches `0.8187` AUC (`+0.0287` over cross-family best member `0.7901`, wide `n=138` CI `[-0.0208, +0.0886]`).
  - On **Shenzhen (`loso_shenzhen`)**, cross-family `E4_stacking` achieves **67.67% acc / 0.7101 AUC** and `E6_diverse_technique` reaches **0.7874 AUC**, while `a2_shenzhen_xrv_dn121_style_rand_s42` remains stronger at `0.8298` AUC.
  - On **NIH (`loso_nih`, clean uncontaminated members only)**, `E4_stacking` achieves **77.16% acc / 0.8457 AUC** and `E3_rank_avg` drives ECE down to **0.0282**, though clean single `a2_nih_convnextt_baseline_s42` (`0.8832` AUC) & zero-shot `BiomedCLIP` (`0.9240` AUC) retain higher discrimination without weaker-member dilution.

## Tests run and outcome
- `tests/test_phase4_5_6_approaches.py::test_a5_ensemble_combiners_and_diversity_smoke`: passed.
