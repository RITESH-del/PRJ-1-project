# TB Chest X-Ray Detection: Final Experimental Report

> **Research Use Only:** Models and results are for research only and are not cleared as a clinical diagnostic device.

## 1. Executive Summary
- **Best Pooled Upper-Bound (`a1_pooled`):** `a1_convnext_tiny_best_s44` — Acc **98.30%**, AUC **0.9985**.
- **Best Clean Cross-Site (`loso_*`):** `a3_biomedclip_loso_nih_zeroshot_s42` — Acc **83.79%**, AUC **0.9240**.
- **Approach 2 Worst-Source Champion:** `xrv_dn121_style_rand` (**72.66%**).
- **Core Finding:** Pooled accuracy (>95%) leverages multi-source memorization and `nih.zip` confounders (NIH Normal vs Belarus TB). LOSO evaluation quantifies true unseen-hospital generalization.

## 2. Data, Provenance, and Clinical Text Inventory
- Canonical non-CLAHE 518x518 manifest: `data/v2/manifest.parquet` (7,800 images: `nih` 7,000, `shenzhen` 662, `montgomery` 138).
- Deduplication via pHash/dHash + Montgomery longitudinal links + Belarus `P<id>C*X*` patient parsing guarantees zero split leakage.
- Non-leaking structured fields (`age`, `sex`) exist on 800 scans (`shenzhen` + `montgomery`); `findings` fields excluded (`leaks`). Private set: none on disk (`loso_private` documented N/A).

## 3. Methodology & Shared Evaluation Harness
- Validated splits (`split_ref.json`, 0 patient/dup overlap).
- Temp scaling and Youden/`sens95` thresholds fit on `val` only.
- Patient-clustered 95% bootstrap CIs and per-source breakdown.

## 4. Approach 1 Results: Pooled Multi-Source Upper Bound
- Total runs: **38** | Best ROC-AUC: **0.998452**.

| Run ID | Model | Scheme | Accuracy (95% CI) | ROC-AUC (95% CI) | Sens | Spec | ECE (raw->cal) | Sources | Flags |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `a1_convnext_tiny_best_s44` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9830 [0.9741, 0.9901] | 0.9985 [0.9973, 0.9993] | 97.49% | 99.10% | 0.017->0.009 | montgomery:90.48%, nih:99.40%, shenzhen:88.30% | <90%:shenzhen |
| `a1_convnext_tiny_best_s46` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9794 [0.9697, 0.9883] | 0.9981 [0.9965, 0.9993] | 97.12% | 98.75% | 0.014->0.007 | montgomery:80.00%, nih:99.30%, shenzhen:87.37% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_best_s43` | `facebook/dinov2-small` | `pooled` | 0.9740 [0.9638, 0.9830] | 0.9975 [0.9952, 0.9992] | 96.23% | 98.57% | 0.022->0.014 | montgomery:70.00%, nih:98.70%, shenzhen:89.47% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_aug_none_s42` | `facebook/dinov2-small` | `pooled` | 0.9677 [0.9569, 0.9775] | 0.9970 [0.9949, 0.9986] | 98.02% | 95.53% | 0.018->0.016 | montgomery:85.00%, nih:98.50%, shenzhen:81.05% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_best_s43` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9731 [0.9627, 0.9822] | 0.9969 [0.9936, 0.9990] | 98.92% | 95.70% | 0.019->0.014 | montgomery:75.00%, nih:99.20%, shenzhen:82.11% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_best_s42` | `facebook/dinov2-small` | `pooled` | 0.9695 [0.9597, 0.9794] | 0.9967 [0.9937, 0.9986] | 95.32% | 98.57% | 0.031->0.024 | montgomery:85.00%, nih:98.00%, shenzhen:88.42% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_best_tta_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9731 [0.9632, 0.9838] | 0.9966 [0.9934, 0.9988] | 96.94% | 97.67% | 0.019->0.008 | montgomery:75.00%, nih:99.20%, shenzhen:82.11% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_best_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9722 [0.9621, 0.9821] | 0.9966 [0.9935, 0.9988] | 96.22% | 98.21% | 0.020->0.011 | montgomery:80.00%, nih:98.90%, shenzhen:83.16% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_aug_none_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9668 [0.9561, 0.9774] | 0.9959 [0.9927, 0.9983] | 95.32% | 98.03% | 0.029->0.019 | montgomery:80.00%, nih:98.20%, shenzhen:84.21% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_loss_label_smoothing_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9686 [0.9571, 0.9793] | 0.9959 [0.9934, 0.9979] | 96.40% | 97.32% | 0.028->0.016 | montgomery:95.00%, nih:98.60%, shenzhen:78.95% | <90%:shenzhen |
| `a1_dinov2_small_loss_focal_s42` | `facebook/dinov2-small` | `pooled` | 0.9758 [0.9666, 0.9857] | 0.9958 [0.9919, 0.9983] | 95.86% | 99.28% | 0.030->0.030 | montgomery:90.00%, nih:98.60%, shenzhen:88.42% | <90%:shenzhen |
| `a1_1e_convnext_small_s42` | `convnext_small` | `pooled` | 0.9704 [0.9605, 0.9804] | 0.9958 [0.9921, 0.9986] | 98.02% | 96.06% | 0.023->0.010 | montgomery:85.00%, nih:99.10%, shenzhen:77.89% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_aug_clahe_scanner_s42` | `facebook/dinov2-small` | `pooled` | 0.9695 [0.9588, 0.9790] | 0.9957 [0.9924, 0.9979] | 96.94% | 96.96% | 0.043->0.044 | montgomery:85.00%, nih:98.00%, shenzhen:88.42% | <90%:montgomery,shenzhen |
| `a1_1c_dinov2_base_s42` | `facebook/dinov2-base` | `pooled` | 0.9749 [0.9651, 0.9838] | 0.9951 [0.9909, 0.9982] | 96.76% | 98.21% | 0.025->0.011 | montgomery:80.00%, nih:98.60%, shenzhen:89.47% | <90%:montgomery,shenzhen |
| `a1_1d_convnext_tiny_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9614 [0.9476, 0.9727] | 0.9949 [0.9916, 0.9972] | 94.60% | 97.67% | 0.027->0.013 | montgomery:85.00%, nih:97.70%, shenzhen:82.11% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_loss_focal_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9605 [0.9473, 0.9718] | 0.9947 [0.9907, 0.9976] | 94.42% | 97.67% | 0.012->0.012 | montgomery:80.00%, nih:97.70%, shenzhen:82.11% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_depth_last2_s42` | `facebook/dinov2-small` | `pooled` | 0.9677 [0.9555, 0.9769] | 0.9946 [0.9910, 0.9974] | 95.68% | 97.85% | 0.026->0.021 | montgomery:85.00%, nih:98.30%, shenzhen:83.16% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_depth_full_s42` | `facebook/dinov2-small` | `pooled` | 0.9767 [0.9676, 0.9848] | 0.9940 [0.9887, 0.9981] | 98.02% | 97.32% | 0.027->0.023 | montgomery:80.00%, nih:99.00%, shenzhen:87.37% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_best_tta_s42` | `facebook/dinov2-small` | `pooled` | 0.9587 [0.9478, 0.9700] | 0.9929 [0.9891, 0.9958] | 94.24% | 97.50% | 0.030->0.019 | montgomery:80.00%, nih:97.10%, shenzhen:86.32% | <90%:montgomery,shenzhen |
| `a1_1f_swin_tiny_s42` | `swin_tiny_patch4_window7_224` | `pooled` | 0.9722 [0.9630, 0.9820] | 0.9929 [0.9877, 0.9976] | 97.66% | 96.78% | 0.031->0.020 | montgomery:75.00%, nih:99.30%, shenzhen:80.00% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_aug_scanner_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9641 [0.9523, 0.9748] | 0.9927 [0.9888, 0.9962] | 96.58% | 96.24% | 0.023->0.009 | montgomery:80.00%, nih:97.80%, shenzhen:85.26% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_best_s44` | `facebook/dinov2-small` | `pooled` | 0.9794 [0.9708, 0.9865] | 0.9921 [0.9868, 0.9959] | 98.56% | 97.31% | 0.031->0.026 | montgomery:90.48%, nih:98.80%, shenzhen:90.43% | clean |
| `a1_convnext_tiny_depth_last4_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9525 [0.9401, 0.9650] | 0.9918 [0.9880, 0.9954] | 94.78% | 95.71% | 0.020->0.014 | montgomery:85.00%, nih:97.10%, shenzhen:77.89% | <90%:montgomery,shenzhen |
| `a1_1b_dinov2_small_s42` | `facebook/dinov2-small` | `pooled` | 0.9776 [0.9693, 0.9858] | 0.9918 [0.9861, 0.9965] | 98.02% | 97.50% | 0.024->0.024 | montgomery:85.00%, nih:99.10%, shenzhen:86.32% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_best_s46` | `facebook/dinov2-small` | `pooled` | 0.9749 [0.9652, 0.9840] | 0.9915 [0.9860, 0.9961] | 96.58% | 98.39% | 0.028->0.020 | montgomery:85.00%, nih:98.60%, shenzhen:88.42% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_aug_clahe_scanner_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9561 [0.9429, 0.9695] | 0.9914 [0.9867, 0.9951] | 93.88% | 97.32% | 0.043->0.045 | montgomery:85.00%, nih:97.40%, shenzhen:78.95% | <90%:montgomery,shenzhen |
| `a1_dinov2_small_best_s45` | `facebook/dinov2-small` | `pooled` | 0.9677 [0.9562, 0.9783] | 0.9912 [0.9851, 0.9961] | 97.49% | 96.06% | 0.028->0.015 | montgomery:70.00%, nih:98.80%, shenzhen:81.05% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_best_s45` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9659 [0.9541, 0.9758] | 0.9901 [0.9842, 0.9951] | 96.23% | 96.95% | 0.031->0.017 | montgomery:75.00%, nih:98.90%, shenzhen:76.84% | <90%:montgomery,shenzhen |
| `a1_convnext_tiny_depth_last2_s42` | `convnext_tiny.in12k_ft_in1k` | `pooled` | 0.9345 [0.9220, 0.9474] | 0.9854 [0.9803, 0.9902] | 90.83% | 96.06% | 0.024->0.024 | montgomery:95.00%, nih:94.70%, shenzhen:80.00% | <90%:shenzhen |
| `a1_1a_xrv_densenet121_s42` | `xrv/densenet121-res224-all` | `pooled` | 0.9399 [0.9263, 0.9541] | 0.9848 [0.9788, 0.9905] | 92.09% | 95.89% | 0.031->0.015 | montgomery:85.00%, nih:95.00%, shenzhen:85.26% | <90%:montgomery,shenzhen |

### Approach 1 Multi-Seed Aggregates
```json
{
  "a1_convnext_tiny_best": {
    "n_seeds": 5,
    "acc_mean": 0.9747,
    "acc_std": 0.0066
  },
  "a1_dinov2_small_best": {
    "n_seeds": 5,
    "acc_mean": 0.9731,
    "acc_std": 0.0046
  },
  "a1_xrv_densenet121_best": {
    "n_seeds": 5,
    "acc_mean": 0.927,
    "acc_std": 0.0072
  }
}
```

## 5. Approach 2 Results: Leave-One-Source-Out Cross-Site
- Rotations: `shenzhen`, `montgomery`, `nih` (`private`: not_applicable_no_private_dataset).

| Run ID | Model | Scheme | Accuracy (95% CI) | ROC-AUC (95% CI) | Sens | Spec | ECE (raw->cal) | Sources | Flags |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `a2_montgomery_xrv_dn121_bn_adapt_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.8333 [0.7728, 0.8933] | 0.9114 [0.8582, 0.9618] | 62.07% | 98.75% | 0.095->0.119 | montgomery:83.33% | <90%:montgomery |
| `a2_montgomery_xrv_dn121_baseline_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.8406 [0.7770, 0.9037] | 0.9074 [0.8588, 0.9580] | 62.07% | 100.00% | 0.117->0.135 | montgomery:84.06% | <90%:montgomery |
| `a2_montgomery_xrv_dn121_intensity_std_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.7899 [0.7210, 0.8561] | 0.9037 [0.8496, 0.9513] | 51.72% | 98.75% | 0.177->0.200 | montgomery:78.99% | <90%:montgomery |
| `a2_montgomery_xrv_dn121_style_rand_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.8333 [0.7681, 0.8975] | 0.8891 [0.8276, 0.9436] | 63.79% | 97.50% | 0.125->0.131 | montgomery:83.33% | <90%:montgomery |
| `a2_nih_convnextt_baseline_s42` | `convnext_tiny.in12k_ft_in1k` | `loso_nih` | 0.7771 [0.7672, 0.7861] | 0.8832 [0.8748, 0.8903] | 90.11% | 65.31% | 0.037->0.060 | nih:77.71% | <90%:nih |
| `a2_montgomery_xrv_dn121_dann_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.8406 [0.7793, 0.8951] | 0.8830 [0.8142, 0.9367] | 77.59% | 88.75% | 0.086->0.099 | montgomery:84.06% | <90%:montgomery |
| `a2_montgomery_xrv_dn121_group_dro_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.8551 [0.7882, 0.9017] | 0.8769 [0.8105, 0.9302] | 75.86% | 92.50% | 0.110->0.102 | montgomery:85.51% | <90%:montgomery |
| `a2_montgomery_xrv_dn121_clahe_scanner_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.8116 [0.7407, 0.8706] | 0.8675 [0.7970, 0.9296] | 62.07% | 95.00% | 0.105->0.124 | montgomery:81.16% | <90%:montgomery |
| `a2_nih_xrv_dn121_bn_adapt_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.8010 [0.7922, 0.8095] | 0.8582 [0.8493, 0.8670] | 77.00% | 83.20% | 0.162->0.169 | nih:80.10% | CONTAM:nih; <90%:nih |
| `a2_montgomery_xrv_dn121_linear_probe_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.7754 [0.6963, 0.8364] | 0.8412 [0.7589, 0.9058] | 72.41% | 81.25% | 0.119->0.098 | montgomery:77.54% | <90%:montgomery |
| `a2_nih_xrv_dn121_style_rand_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.7776 [0.7687, 0.7872] | 0.8337 [0.8232, 0.8433] | 68.37% | 87.14% | 0.181->0.125 | nih:77.76% | CONTAM:nih; <90%:nih |
| `a2_shenzhen_xrv_dn121_style_rand_s42` | `xrv/densenet121-res224-all` | `loso_shenzhen` | 0.7266 [0.6918, 0.7583] | 0.8298 [0.7981, 0.8619] | 55.95% | 89.88% | 0.127->0.179 | shenzhen:72.66% | <90%:shenzhen |
| `a2_shenzhen_xrv_dn121_bn_adapt_s42` | `xrv/densenet121-res224-all` | `loso_shenzhen` | 0.6752 [0.6382, 0.7093] | 0.8264 [0.7926, 0.8576] | 42.26% | 93.56% | 0.124->0.171 | shenzhen:67.52% | <90%:shenzhen |
| `a2_shenzhen_xrv_dn121_baseline_s42` | `xrv/densenet121-res224-all` | `loso_shenzhen` | 0.7160 [0.6835, 0.7462] | 0.8176 [0.7834, 0.8493] | 58.33% | 85.28% | 0.092->0.152 | shenzhen:71.60% | <90%:shenzhen |
| `a2_nih_xrv_dn121_baseline_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.7594 [0.7501, 0.7686] | 0.8140 [0.8036, 0.8232] | 66.26% | 85.63% | 0.192->0.109 | nih:75.94% | CONTAM:nih; <90%:nih |
| `a2_montgomery_convnextt_baseline_s42` | `convnext_tiny.in12k_ft_in1k` | `loso_montgomery` | 0.7246 [0.6487, 0.7878] | 0.7901 [0.7070, 0.8547] | 63.79% | 78.75% | 0.192->0.092 | montgomery:72.46% | <90%:montgomery |
| `a2_nih_xrv_dn121_intensity_std_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.7171 [0.7076, 0.7270] | 0.7808 [0.7698, 0.7913] | 75.23% | 68.20% | 0.192->0.092 | nih:71.71% | CONTAM:nih; <90%:nih |
| `a2_montgomery_dinov2s_group_dro_s42` | `facebook/dinov2-small` | `loso_montgomery` | 0.7029 [0.6336, 0.7778] | 0.7711 [0.6971, 0.8504] | 31.03% | 98.75% | 0.338->0.325 | montgomery:70.29% | <90%:montgomery |
| `a2_nih_dinov2s_clahe_scanner_s42` | `facebook/dinov2-small` | `loso_nih` | 0.6627 [0.6511, 0.6736] | 0.7503 [0.7398, 0.7608] | 73.43% | 59.11% | 0.184->0.105 | nih:66.27% | <90%:nih |
| `a2_montgomery_dinov2s_clahe_scanner_s42` | `facebook/dinov2-small` | `loso_montgomery` | 0.6304 [0.5507, 0.7061] | 0.7436 [0.6598, 0.8324] | 12.07% | 100.00% | 0.362->0.339 | montgomery:63.04% | <90%:montgomery |
| `a2_montgomery_dinov2s_style_rand_s42` | `facebook/dinov2-small` | `loso_montgomery` | 0.5870 [0.5052, 0.6644] | 0.7404 [0.6467, 0.8281] | 1.72% | 100.00% | 0.357->0.332 | montgomery:58.70% | <90%:montgomery |
| `a2_nih_xrv_dn121_linear_probe_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.6669 [0.6561, 0.6765] | 0.7267 [0.7149, 0.7380] | 54.46% | 78.91% | 0.117->0.161 | nih:66.69% | CONTAM:nih; <90%:nih |
| `a2_shenzhen_dinov2s_baseline_s42` | `facebook/dinov2-small` | `loso_shenzhen` | 0.6435 [0.6026, 0.6798] | 0.7258 [0.6855, 0.7634] | 43.15% | 86.20% | 0.322->0.253 | shenzhen:64.35% | <90%:shenzhen |
| `a2_shenzhen_xrv_dn121_dann_s42` | `xrv/densenet121-res224-all` | `loso_shenzhen` | 0.6299 [0.5921, 0.6662] | 0.7240 [0.6808, 0.7626] | 36.61% | 90.18% | 0.087->0.131 | shenzhen:62.99% | <90%:shenzhen |
| `a2_shenzhen_xrv_dn121_intensity_std_s42` | `xrv/densenet121-res224-all` | `loso_shenzhen` | 0.6239 [0.5853, 0.6564] | 0.7233 [0.6827, 0.7642] | 31.25% | 94.48% | 0.172->0.247 | shenzhen:62.39% | <90%:shenzhen |
| `a2_montgomery_dinov2s_baseline_s42` | `facebook/dinov2-small` | `loso_montgomery` | 0.5870 [0.5052, 0.6644] | 0.7227 [0.6325, 0.8119] | 1.72% | 100.00% | 0.373->0.340 | montgomery:58.70% | <90%:montgomery |
| `a2_nih_xrv_dn121_clahe_scanner_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.6777 [0.6671, 0.6865] | 0.7209 [0.7093, 0.7325] | 63.26% | 72.29% | 0.068->0.121 | nih:67.77% | CONTAM:nih; <90%:nih |
| `a2_nih_xrv_dn121_group_dro_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.6669 [0.6563, 0.6760] | 0.7185 [0.7059, 0.7307] | 55.89% | 77.49% | 0.099->0.162 | nih:66.69% | CONTAM:nih; <90%:nih |
| `a2_shenzhen_dinov2s_clahe_scanner_s42` | `facebook/dinov2-small` | `loso_shenzhen` | 0.5997 [0.5604, 0.6405] | 0.7176 [0.6800, 0.7546] | 30.36% | 90.49% | 0.475->0.447 | shenzhen:59.97% | <90%:shenzhen |
| `a2_shenzhen_convnextt_baseline_s42` | `convnext_tiny.in12k_ft_in1k` | `loso_shenzhen` | 0.6541 [0.6177, 0.6881] | 0.7116 [0.6705, 0.7477] | 58.33% | 72.70% | 0.286->0.226 | shenzhen:65.41% | <90%:shenzhen |

## 6. Approach 3 Results: Chest X-Ray Foundation Models
- Clean runs: **52** / **56**. Overlaps (`nih` on `xrv/densenet121-res224-all`) carry `CONTAM:nih` flags; gated/form weights documented in `docs/foundation_models.md`.

| Run ID | Model | Scheme | Accuracy (95% CI) | ROC-AUC (95% CI) | Sens | Spec | ECE (raw->cal) | Sources | Flags |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `a3_xrv_all_pooled_linprobe_s42` | `xrv/densenet121-res224-all` | `pooled` | 0.9578 [0.9463, 0.9689] | 0.9944 [0.9914, 0.9970] | 97.12% | 94.45% | 0.025->0.016 | montgomery:85.00%, nih:97.60%, shenzhen:78.95% | CONTAM:nih; <90%:montgomery,shenzhen |
| `a3_biomedclip_pooled_last2_s42` | `biomedclip` | `pooled` | 0.9722 [0.9625, 0.9811] | 0.9944 [0.9897, 0.9977] | 96.40% | 98.03% | 0.058->0.016 | montgomery:80.00%, nih:98.50%, shenzhen:87.37% | <90%:montgomery,shenzhen |
| `a3_biomedclip_pooled_full_s42` | `biomedclip` | `pooled` | 0.9641 [0.9527, 0.9743] | 0.9942 [0.9889, 0.9973] | 93.88% | 98.93% | 0.053->0.017 | montgomery:75.00%, nih:97.80%, shenzhen:86.32% | <90%:montgomery,shenzhen |
| `a3_biomedclip_pooled_linprobe_s42` | `biomedclip` | `pooled` | 0.9534 [0.9404, 0.9659] | 0.9933 [0.9906, 0.9959] | 93.35% | 97.32% | 0.015->0.008 | montgomery:70.00%, nih:97.40%, shenzhen:78.95% | <90%:montgomery,shenzhen |
| `a3_clip_vitb32_pooled_full_s42` | `clip` | `pooled` | 0.9623 [0.9504, 0.9730] | 0.9929 [0.9885, 0.9967] | 93.88% | 98.57% | 0.171->0.007 | montgomery:80.00%, nih:97.60%, shenzhen:85.26% | <90%:montgomery,shenzhen |
| `a3_xrv_pc_pooled_linprobe_s42` | `xrv/densenet121-res224-pc` | `pooled` | 0.9507 [0.9395, 0.9623] | 0.9908 [0.9867, 0.9943] | 96.22% | 93.92% | 0.025->0.008 | montgomery:70.00%, nih:96.90%, shenzhen:81.05% | <90%:montgomery,shenzhen |
| `a3_clip_vitb32_pooled_linprobe_s42` | `clip` | `pooled` | 0.9426 [0.9283, 0.9566] | 0.9896 [0.9856, 0.9931] | 93.17% | 95.35% | 0.028->0.012 | montgomery:40.00%, nih:97.70%, shenzhen:69.47% | <90%:montgomery,shenzhen |
| `a3_dinov2s_pooled_linprobe_s42` | `facebook/dinov2-small` | `pooled` | 0.9480 [0.9320, 0.9603] | 0.9891 [0.9839, 0.9929] | 92.45% | 97.14% | 0.034->0.014 | montgomery:75.00%, nih:97.60%, shenzhen:69.47% | <90%:montgomery,shenzhen |
| `a3_xrv_chex_pooled_linprobe_s42` | `xrv/densenet121-res224-chex` | `pooled` | 0.9390 [0.9244, 0.9512] | 0.9857 [0.9805, 0.9904] | 91.19% | 96.60% | 0.021->0.018 | montgomery:60.00%, nih:96.70%, shenzhen:71.58% | <90%:montgomery,shenzhen |
| `a3_xrv_chex_pooled_full_s42` | `xrv/densenet121-res224-chex` | `pooled` | 0.8780 [0.8573, 0.8978] | 0.9539 [0.9423, 0.9651] | 82.55% | 93.02% | 0.093->0.030 | montgomery:70.00%, nih:89.00%, shenzhen:78.95% | <90%:montgomery,nih,shenzhen |
| `a3_xrv_pc_pooled_full_s42` | `xrv/densenet121-res224-pc` | `pooled` | 0.8789 [0.8607, 0.8968] | 0.9434 [0.9280, 0.9560] | 90.29% | 85.51% | 0.100->0.032 | montgomery:90.00%, nih:88.50%, shenzhen:81.05% | <90%:nih,shenzhen |
| `a3_biomedclip_loso_nih_zeroshot_s42` | `biomedclip` | `loso_nih` | 0.8379 [0.8286, 0.8466] | 0.9240 [0.9171, 0.9302] | 88.54% | 79.03% | 0.163->0.220 | nih:83.79% | <90%:nih |
| `a3_xrv_all_pooled_full_s42` | `xrv/densenet121-res224-all` | `pooled` | 0.8457 [0.8234, 0.8673] | 0.9200 [0.9026, 0.9379] | 86.15% | 83.01% | 0.117->0.043 | montgomery:90.00%, nih:85.40%, shenzhen:74.74% | CONTAM:nih; <90%:nih,shenzhen |
| `a3_biomedclip_pooled_zeroshot_s42` | `biomedclip` | `pooled` | 0.8323 [0.8088, 0.8567] | 0.9039 [0.8858, 0.9228] | 82.37% | 84.08% | 0.150->0.124 | montgomery:85.00%, nih:84.20%, shenzhen:72.63% | <90%:montgomery,nih,shenzhen |
| `a3_biomedclip_loso_montgomery_zeroshot_s42` | `biomedclip` | `loso_montgomery` | 0.8768 [0.8168, 0.9289] | 0.8877 [0.8233, 0.9490] | 72.41% | 98.75% | 0.169->0.151 | montgomery:87.68% | <90%:montgomery |
| `a3_biomedclip_loso_nih_linprobe_s42` | `biomedclip` | `loso_nih` | 0.8021 [0.7930, 0.8102] | 0.8654 [0.8562, 0.8731] | 69.03% | 91.40% | 0.119->0.115 | nih:80.21% | <90%:nih |
| `a3_xrv_all_loso_montgomery_full_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.8116 [0.7444, 0.8705] | 0.8630 [0.7862, 0.9223] | 65.52% | 92.50% | 0.106->0.108 | montgomery:81.16% | CONTAM:nih; <90%:montgomery |
| `a3_xrv_all_loso_nih_linprobe_s42` | `xrv/densenet121-res224-all` | `loso_nih` | 0.7784 [0.7697, 0.7861] | 0.8466 [0.8382, 0.8548] | 67.20% | 88.49% | 0.070->0.056 | nih:77.84% | CONTAM:nih; <90%:nih |
| `a3_xrv_chex_pooled_last2_s42` | `xrv/densenet121-res224-chex` | `pooled` | 0.7444 [0.7181, 0.7738] | 0.8291 [0.8056, 0.8564] | 76.98% | 71.91% | 0.122->0.051 | montgomery:50.00%, nih:75.50%, shenzhen:68.42% | <90%:montgomery,nih,shenzhen |
| `a3_xrv_all_loso_montgomery_linprobe_s42` | `xrv/densenet121-res224-all` | `loso_montgomery` | 0.7826 [0.7171, 0.8516] | 0.8226 [0.7474, 0.8960] | 65.52% | 87.50% | 0.123->0.135 | montgomery:78.26% | CONTAM:nih; <90%:montgomery |
| `a3_xrv_pc_loso_montgomery_full_s42` | `xrv/densenet121-res224-pc` | `loso_montgomery` | 0.7464 [0.6654, 0.8082] | 0.8183 [0.7386, 0.8848] | 46.55% | 95.00% | 0.147->0.183 | montgomery:74.64% | <90%:montgomery |
| `a3_biomedclip_loso_montgomery_last2_s42` | `biomedclip` | `loso_montgomery` | 0.6739 [0.6000, 0.7456] | 0.7874 [0.6949, 0.8657] | 81.03% | 57.50% | 0.200->0.239 | montgomery:67.39% | <90%:montgomery |
| `a3_biomedclip_loso_montgomery_full_s42` | `biomedclip` | `loso_montgomery` | 0.7319 [0.6481, 0.7993] | 0.7837 [0.6949, 0.8579] | 67.24% | 77.50% | 0.191->0.251 | montgomery:73.19% | <90%:montgomery |
| `a3_xrv_pc_loso_montgomery_linprobe_s42` | `xrv/densenet121-res224-pc` | `loso_montgomery` | 0.7464 [0.6776, 0.8117] | 0.7823 [0.6987, 0.8604] | 70.69% | 77.50% | 0.134->0.138 | montgomery:74.64% | <90%:montgomery |
| `a3_biomedclip_loso_nih_full_s42` | `biomedclip` | `loso_nih` | 0.7181 [0.7073, 0.7283] | 0.7811 [0.7692, 0.7916] | 61.94% | 81.69% | 0.092->0.076 | nih:71.81% | <90%:nih |
| `a3_biomedclip_loso_shenzhen_zeroshot_s42` | `biomedclip` | `loso_shenzhen` | 0.6888 [0.6511, 0.7213] | 0.7804 [0.7417, 0.8090] | 44.05% | 94.48% | 0.178->0.268 | shenzhen:68.88% | <90%:shenzhen |
| `a3_biomedclip_loso_shenzhen_linprobe_s42` | `biomedclip` | `loso_shenzhen` | 0.6495 [0.6133, 0.6889] | 0.7650 [0.7291, 0.8000] | 37.80% | 92.94% | 0.143->0.151 | shenzhen:64.95% | <90%:shenzhen |
| `a3_biomedclip_loso_montgomery_linprobe_s42` | `biomedclip` | `loso_montgomery` | 0.6739 [0.5926, 0.7501] | 0.7397 [0.6494, 0.8232] | 79.31% | 58.75% | 0.229->0.238 | montgomery:67.39% | <90%:montgomery |
| `a3_xrv_chex_loso_montgomery_full_s42` | `xrv/densenet121-res224-chex` | `loso_montgomery` | 0.6739 [0.5956, 0.7473] | 0.7381 [0.6401, 0.8128] | 55.17% | 76.25% | 0.076->0.171 | montgomery:67.39% | <90%:montgomery |
| `a3_xrv_pc_loso_nih_linprobe_s42` | `xrv/densenet121-res224-pc` | `loso_nih` | 0.6614 [0.6505, 0.6725] | 0.7251 [0.7142, 0.7358] | 52.97% | 79.31% | 0.184->0.212 | nih:66.14% | <90%:nih |

### Embedding Geometry (UMAP Disease vs. Source Silhouette)
```json
{
  "biomedclip": {
    "n_points": 1800,
    "silhouette_disease": 0.472,
    "silhouette_source": -0.0303
  },
  "clip_vitb32": {
    "n_points": 1800,
    "silhouette_disease": 0.4148,
    "silhouette_source": 0.1644
  },
  "dinov2s": {
    "n_points": 1800,
    "silhouette_disease": 0.226,
    "silhouette_source": -0.1387
  },
  "xrv_all": {
    "n_points": 1800,
    "silhouette_disease": 0.2873,
    "silhouette_source": -0.0192
  },
  "xrv_chex": {
    "n_points": 1800,
    "silhouette_disease": 0.2162,
    "silhouette_source": -0.2329
  },
  "xrv_pc": {
    "n_points": 1800,
    "silhouette_disease": 0.2262,
    "silhouette_source": -0.2689
  }
}
```

## 7. Approach 4 Results: Privileged Structured-Text Supervision
- Covered subset: **800 scans** (`shenzhen` + `montgomery`).
- Inference verified strictly image-only via `predict_image_only`.

| Run ID | Model | Scheme | Accuracy (95% CI) | ROC-AUC (95% CI) | Sens | Spec | ECE (raw->cal) | Sources | Flags |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `a4_pooled_text_w05_s42` | `xrv/densenet121-res224-chex` | `pooled` | 0.7826 [0.7030, 0.8516] | 0.8590 [0.7840, 0.9216] | 87.50% | 69.49% | 0.231->0.223 | montgomery:70.00%, shenzhen:80.00% | <90%:montgomery,shenzhen |
| `a4_pooled_notext_s42` | `xrv/densenet121-res224-chex` | `pooled` | 0.7478 [0.6667, 0.8096] | 0.8577 [0.7859, 0.9224] | 87.50% | 62.71% | 0.160->0.211 | montgomery:55.00%, shenzhen:78.95% | <90%:montgomery,shenzhen |
| `a4_loso_montgomery_notext_s42` | `xrv/densenet121-res224-chex` | `loso_montgomery` | 0.5725 [0.4891, 0.6478] | 0.6530 [0.5463, 0.7317] | 53.45% | 60.00% | 0.060->0.086 | montgomery:57.25% | <90%:montgomery |
| `a4_loso_montgomery_text_w05_s42` | `xrv/densenet121-res224-chex` | `loso_montgomery` | 0.5725 [0.4891, 0.6478] | 0.6517 [0.5462, 0.7310] | 53.45% | 60.00% | 0.060->0.087 | montgomery:57.25% | <90%:montgomery |
| `a4_loso_shenzhen_notext_s42` | `xrv/densenet121-res224-chex` | `loso_shenzhen` | 0.3897 [0.3520, 0.4238] | 0.3599 [0.3127, 0.4084] | 55.65% | 21.78% | 0.146->0.355 | shenzhen:38.97% | <90%:shenzhen |
| `a4_loso_shenzhen_text_w01_s42` | `xrv/densenet121-res224-chex` | `loso_shenzhen` | 0.3882 [0.3520, 0.4238] | 0.3565 [0.3110, 0.4036] | 54.76% | 22.39% | 0.158->0.349 | shenzhen:38.82% | <90%:shenzhen |
| `a4_loso_shenzhen_text_w05_s42` | `xrv/densenet121-res224-chex` | `loso_shenzhen` | 0.3882 [0.3520, 0.4238] | 0.3563 [0.3109, 0.4035] | 54.76% | 22.39% | 0.160->0.347 | shenzhen:38.82% | <90%:shenzhen |
| `a4_loso_shenzhen_unfreezetext_s42` | `xrv/densenet121-res224-chex` | `loso_shenzhen` | 0.3882 [0.3520, 0.4238] | 0.3563 [0.3108, 0.4035] | 54.76% | 22.39% | 0.160->0.347 | shenzhen:38.82% | <90%:shenzhen |
| `a4_loso_shenzhen_sexonly_s42` | `xrv/densenet121-res224-chex` | `loso_shenzhen` | 0.3882 [0.3520, 0.4238] | 0.3563 [0.3108, 0.4036] | 54.76% | 22.39% | 0.160->0.347 | shenzhen:38.82% | <90%:shenzhen |
| `a4_loso_shenzhen_dropout025_s42` | `xrv/densenet121-res224-chex` | `loso_shenzhen` | 0.3882 [0.3520, 0.4238] | 0.3563 [0.3109, 0.4035] | 54.76% | 22.39% | 0.160->0.347 | shenzhen:38.82% | <90%:shenzhen |
| `a4_loso_shenzhen_text_w10_s42` | `xrv/densenet121-res224-chex` | `loso_shenzhen` | 0.3882 [0.3520, 0.4238] | 0.3561 [0.3107, 0.4033] | 54.76% | 22.39% | 0.160->0.347 | shenzhen:38.82% | <90%:shenzhen |

### With-Text vs. Without-Text Paired Deltas
```json
[
  {
    "split": "pooled",
    "without_text_auc": 0.857748,
    "with_text_auc": 0.858959,
    "without_text_acc": 0.747826,
    "with_text_acc": 0.782609,
    "auc_delta": 0.0012,
    "ci95": [
      -0.0129,
      0.0165
    ],
    "significant": false
  },
  {
    "split": "loso_shenzhen",
    "without_text_auc": 0.359891,
    "with_text_auc": 0.356294,
    "without_text_acc": 0.389728,
    "with_text_acc": 0.388218,
    "auc_delta": -0.0036,
    "ci95": [
      -0.0058,
      -0.0018
    ],
    "significant": true
  },
  {
    "split": "loso_montgomery",
    "without_text_auc": 0.653017,
    "with_text_auc": 0.651724,
    "without_text_acc": 0.572464,
    "with_text_acc": 0.572464,
    "auc_delta": -0.0013,
    "ci95": [
      -0.0038,
      0.0005
    ],
    "significant": false
  }
]
```

## 8. Approach 5 Results: Ensembles & Stacking
- Ensembles from saved predictions/caches: **23** runs.

| Run ID | Model | Scheme | Accuracy (95% CI) | ROC-AUC (95% CI) | Sens | Spec | ECE (raw->cal) | Sources | Flags |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `a5_pooled_E1_simple_avg_s42` | `ensemble_E1_simple_avg` | `pooled` | 0.9803 [0.9707, 0.9883] | 0.9984 [0.9969, 0.9995] | 97.48% | 98.57% | 0.028->0.012 | montgomery:90.00%, nih:99.40%, shenzhen:85.26% | <90%:shenzhen |
| `a5_pooled_E4_stacking_s42` | `ensemble_E4_stacking` | `pooled` | 0.9812 [0.9730, 0.9892] | 0.9984 [0.9968, 0.9995] | 97.84% | 98.39% | 0.015->0.008 | montgomery:85.00%, nih:99.50%, shenzhen:86.32% | <90%:montgomery,shenzhen |
| `a5_pooled_E2_weighted_avg_s42` | `ensemble_E2_weighted_avg` | `pooled` | 0.9785 [0.9694, 0.9876] | 0.9979 [0.9961, 0.9993] | 97.48% | 98.21% | 0.018->0.009 | montgomery:80.00%, nih:99.20%, shenzhen:87.37% | <90%:montgomery,shenzhen |
| `a5_pooled_E3_rank_avg_s42` | `ensemble_E3_rank_avg` | `pooled` | 0.9794 [0.9714, 0.9874] | 0.9968 [0.9937, 0.9989] | 98.20% | 97.67% | 0.231->0.007 | montgomery:75.00%, nih:99.50%, shenzhen:86.32% | <90%:montgomery,shenzhen |
| `a5_pooled_E5_embedding_gbdt_s42` | `ensemble_E5_embedding_gbdt` | `pooled` | 0.9677 [0.9575, 0.9792] | 0.9958 [0.9932, 0.9978] | 95.14% | 98.39% | 0.019->0.016 | montgomery:75.00%, nih:98.20%, shenzhen:86.32% | <90%:montgomery,shenzhen |
| `a5_loso_montgomery_E6_diverse_technique_s42` | `ensemble_E2_weighted_avg` | `loso_montgomery` | 0.8116 [0.7500, 0.8834] | 0.9110 [0.8596, 0.9569] | 56.90% | 98.75% | 0.165->0.167 | montgomery:81.16% | <90%:montgomery |
| `a5_loso_nih_E1_simple_avg_s42` | `ensemble_E1_simple_avg` | `loso_nih` | 0.7540 [0.7436, 0.7636] | 0.8462 [0.8361, 0.8559] | 82.91% | 67.89% | 0.092->0.070 | nih:75.40% | <90%:nih |
| `a5_loso_nih_E4_stacking_s42` | `ensemble_E4_stacking` | `loso_nih` | 0.7716 [0.7609, 0.7820] | 0.8457 [0.8360, 0.8551] | 75.54% | 78.77% | 0.079->0.042 | nih:77.16% | <90%:nih |
| `a5_loso_nih_E3_rank_avg_s42` | `ensemble_E3_rank_avg` | `loso_nih` | 0.7666 [0.7571, 0.7753] | 0.8432 [0.8323, 0.8517] | 71.94% | 81.37% | 0.078->0.028 | nih:76.66% | <90%:nih |
| `a5_loso_nih_E2_weighted_avg_s42` | `ensemble_E2_weighted_avg` | `loso_nih` | 0.7610 [0.7512, 0.7713] | 0.8384 [0.8305, 0.8471] | 67.49% | 84.71% | 0.070->0.069 | nih:76.10% | <90%:nih |
| `a5_loso_nih_E5_embedding_gbdt_s42` | `ensemble_E5_embedding_gbdt` | `loso_nih` | 0.7551 [0.7443, 0.7661] | 0.8224 [0.8130, 0.8315] | 65.69% | 85.34% | 0.039->0.041 | nih:75.51% | <90%:nih |
| `a5_loso_montgomery_E2_weighted_avg_s42` | `ensemble_E2_weighted_avg` | `loso_montgomery` | 0.7246 [0.6518, 0.8015] | 0.8187 [0.7434, 0.8847] | 68.97% | 75.00% | 0.121->0.166 | montgomery:72.46% | <90%:montgomery |
| `a5_loso_montgomery_E4_stacking_s42` | `ensemble_E4_stacking` | `loso_montgomery` | 0.7609 [0.6883, 0.8276] | 0.8155 [0.7475, 0.8810] | 53.45% | 92.50% | 0.162->0.190 | montgomery:76.09% | <90%:montgomery |
| `a5_loso_montgomery_E1_simple_avg_s42` | `ensemble_E1_simple_avg` | `loso_montgomery` | 0.7536 [0.6814, 0.8149] | 0.8153 [0.7462, 0.8803] | 51.72% | 92.50% | 0.112->0.143 | montgomery:75.36% | <90%:montgomery |
| `a5_loso_montgomery_E3_rank_avg_s42` | `ensemble_E3_rank_avg` | `loso_montgomery` | 0.7029 [0.6275, 0.7754] | 0.8010 [0.7117, 0.8658] | 74.14% | 67.50% | 0.096->0.246 | montgomery:70.29% | <90%:montgomery |
| `a5_loso_shenzhen_E6_diverse_technique_s42` | `ensemble_E2_weighted_avg` | `loso_shenzhen` | 0.6662 [0.6269, 0.6979] | 0.7874 [0.7520, 0.8265] | 44.64% | 89.26% | 0.191->0.194 | shenzhen:66.62% | <90%:shenzhen |
| `a5_loso_montgomery_E5_embedding_gbdt_s42` | `ensemble_E5_embedding_gbdt` | `loso_montgomery` | 0.7029 [0.6221, 0.7770] | 0.7472 [0.6615, 0.8266] | 48.28% | 86.25% | 0.166->0.183 | montgomery:70.29% | <90%:montgomery |
| `a5_loso_shenzhen_E2_weighted_avg_s42` | `ensemble_E2_weighted_avg` | `loso_shenzhen` | 0.6526 [0.6208, 0.6889] | 0.7103 [0.6737, 0.7465] | 78.57% | 51.53% | 0.212->0.226 | shenzhen:65.26% | <90%:shenzhen |
| `a5_loso_shenzhen_E4_stacking_s42` | `ensemble_E4_stacking` | `loso_shenzhen` | 0.6767 [0.6404, 0.7130] | 0.7101 [0.6740, 0.7473] | 66.37% | 69.02% | 0.271->0.283 | shenzhen:67.67% | <90%:shenzhen |
| `a5_loso_shenzhen_E1_simple_avg_s42` | `ensemble_E1_simple_avg` | `loso_shenzhen` | 0.6722 [0.6373, 0.7100] | 0.7085 [0.6727, 0.7464] | 65.48% | 69.02% | 0.260->0.281 | shenzhen:67.22% | <90%:shenzhen |

## 9. Cross-Approach Leaderboard & Recommendation
- **Best Pooled Single:** `a1_convnext_tiny_best_s44` (98.30%, AUC 0.9985).
- **Best Clean Cross-Site:** `a3_biomedclip_loso_nih_zeroshot_s42` (83.79%, AUC 0.9240).
- **Recommendation:** Use CXR-pretrained or diverse cross-family ensembles with validation-side temperature scaling; recalibrate threshold locally before screening in an unseen clinic.

## 10. Limitations & Underperforming Runs
- Every run including <90% per-source splits is preserved in `results/results_index.json` (`n=138` Montgomery carries wide CIs).

## 11. Reproduction Guide
```bash
.venv/bin/tb data build
.venv/bin/tb train --config configs/approach1_pooled/a1_1b_dinov2_small_s42.toml
.venv/bin/tb eval --run results/a1_pooled/a1_1b_dinov2_small_s42 --recompute
.venv/bin/tb dashboard build
.venv/bin/tb report --out docs/final_report.md
```

## 12. Research-Use-Only Statement
Research use only — not a medical or clinical diagnostic device.
