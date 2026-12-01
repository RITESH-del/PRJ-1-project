# Handoff: Training Engineer B (Approach 2 LOSO & Domain Adaptation)

Date: 2026-12-01  
Branch and last commit: `main` (Gate 2b verified)

## What changed
- Implemented `src/tb_detection/core/train/domain.py` and `src/tb_detection/approaches/a2_loso/suite.py`:
  - Domain generalization & adaptation suite across zero-leakage Leave-One-Source-Out splits (`loso_shenzhen_s42`, `loso_montgomery_s42`, `loso_nih_s42`):
    `baseline`, `clahe_scanner`, `intensity_std`, `dann` (gradient reversal domain discriminator), `group_dro` (worst-group loss reweighting), `style_rand` (MixStyle / affine feature perturbation), `bn_adapt` (test-time BatchNorm running-stats adaptation), and `linear_probe`.
  - Audited `xrv/densenet121-res224-all` (`xrv_dn121`) on `loso_nih` and marked all 8 `a2_nih_xrv_dn121_*` runs with `flags.contaminated_sources: ["nih"]` because NIH ChestX-ray14 is part of `densenet121-res224-all` pretraining.
- Executed `45/48` Approach 2 LOSO runs (`100%` of `xrv_dn121` 24/24, `100%` of `convnextt_baseline` 3/3, `100%` of `dinov2s` `montgomery` & `nih` 14/14, `4/7` `dinov2s` `shenzhen`). At 14:07 IST, Kubernetes node `bmu-worker` went `NotReady` before the final 3 optional `shenzhen_dinov2s_{intensity_std,linear_probe,style_rand}` runs (Decision 008; `a3_dinov2s_loso_shenzhen_linprobe_s42` already covers Shenzhen `dinov2s` linear probe in Approach 3). Private rotation `loso_private` is documented N/A (Decision 002).

## Commands to reproduce
```bash
.venv/bin/tb train --config configs/approach2_loso/a2_shenzhen_xrv_dn121_style_rand_s42.toml
.venv/bin/tb eval --run results/a2_loso/a2_shenzhen_xrv_dn121_style_rand_s42 --recompute
```

## Result paths
- `results/a2_loso/<run_id>/{metrics.json,predictions.csv,curves.json,calibration.json,errors.json}` (`45` runs)
- `results/a2_loso/summary.json`

## Key findings (Honesty Rules enforced)
- **Best Worst-Source Domain-Generalizing Method (`xrv_dn121_style_rand`):** Worst-source accuracy **72.66%**, mean cross-site accuracy **77.92%** (`shenzhen: 72.66% / 0.8298 AUC`, `montgomery: 83.33% / 0.8891 AUC`, `nih [contam]: 77.76% / 0.8337 AUC`), ahead of `xrv_dn121_baseline` (`71.60%` worst / `77.20%` mean).
- **Clean Holdout Best per Site:**
  - Unseen **Shenzhen (`n=662`)**: `a2_shenzhen_xrv_dn121_style_rand_s42` — **72.66%** (`[0.6918, 0.7583]`, **0.8298** ROC-AUC); `bn_adapt` **0.8264** AUC.
  - Unseen **Montgomery (`n=138`)**: `a2_montgomery_xrv_dn121_group_dro_s42` — **85.51%** (`[0.7882, 0.9017]`, `0.8769` AUC); `bn_adapt` reaches **0.9114** AUC (`83.33%`).
  - Unseen **NIH (`n=7,000`, excluding contaminated `xrv_all`)**: `a2_nih_convnextt_baseline_s42` — **77.71%** (`[0.7672, 0.7861]`, **0.8832** ROC-AUC).
- **Calibration & Operating-Point Drift Under Shift:** Locking Youden thresholds on training sources leads to severe sensitivity drops on unseen scanners (e.g., `xrv_dn121_style_rand`: `val_sens 94.50%` -> `test_sens 55.95%` on Shenzhen; `dinov2s_baseline`: `val_sens 98.54%` -> `test_sens 1.72%` on Montgomery; ECE rises on Shenzhen from `0.1273` raw to `0.1786` temp-scaled). No single LOSO model reaches >=90% accuracy on unseen hospitals.

## Tests run and outcome
- `tests/test_phase2_approaches.py` (`test_a2_domain_losses_and_adaptation_smoke`): passed.
- Direct check across all 45 `predictions.csv` vs `metrics.json` (plus `tb eval --recompute`): exact match (`diff = 0.000000` vs stored CSV predictions).
