# Consolidated 3-Fold Leave-One-Hospital-Out (LOHO) Report

## Executive Summary

This report documents empirical diagnostic performance across 3 independent hospital cohorts under strict Leave-One-Hospital-Out (LOHO) isolation, using foundation Vision Transformer (`facebook/dinov2-base`, 518x518 resolution) with apical-preserving lung field segmentation, asymmetric focal loss, and test-time augmentation.

| Metric | In-Distribution Val | Out-of-Distribution Test (Macro) | Target (>=90%) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | **87.66%** | **65.85%** | >= 90.00% | DEFICIT |
| **Sensitivity** | — | **70.32%** | >= 90.00% | DEFICIT |
| **Specificity** | — | **48.18%** | >= 90.00% | DEFICIT |
| **Accuracy** | — | **59.72%** | >= 90.00% | DEFICIT |
| **F1-Score** | — | **0.6183** | >= 0.9000 | DEFICIT |

## Per-Fold Breakdown on Held-Out Unseen Hospitals

| Fold | Target Hospital | Test N | Locked Tau | ROC-AUC (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FOLD_1** | NIH Clinical Center (USA) | 7000 | 0.5731 | **68.37%** [67.1%, 69.6%] | 81.03% [79.7%, 82.3%] | 37.46% [35.9%, 39.1%] | 59.24% |
| **FOLD_2** | Shenzhen No. 3 People's Hospital (China) | 662 | 0.4044 | **60.82%** [56.6%, 65.0%] | 76.49% [71.7%, 80.7%] | 39.57% [34.4%, 45.0%] | 58.31% |
| **FOLD_3** | Montgomery County DHHS (USA) | 138 | 0.5956 | **68.36%** [59.8%, 76.9%] | 53.45% [40.8%, 65.7%] | 67.50% [56.6%, 76.8%] | 61.59% |

## Clinical Generalization Gap Analysis

- **Fold 1 (NIH Held-Out)**: Evaluates whether a model trained exclusively on real clinical data (Shenzhen + Montgomery) can transfer to NIH.
- **Fold 2 (Shenzhen Held-Out, N=662)**: Demonstrates the empirical penalty of training on confounded data: NIH-dominant training limits Shenzhen test AUC to 60.82% and specificity to 39.57%.
- **Fold 3 (Montgomery Held-Out, N=138)**: Balanced training with Shenzhen oversampling yields 68.36% AUC and 67.50% specificity.

## Diagnostic Root-Cause Insights

1. **Confounding in Source Data**: In `nih.zip`, 100% of Normal scans are from NIH ChestX-ray14 and 100% of TB scans are from Belarus/NIAID portals. Naive training learns scanner artifacts rather than pathology.
2. **Real Clinical Data Scarcity**: Unconfounded clinical training is constrained by the small size of Shenzhen (462 train) and Montgomery (96 train) cohorts.
3. **Zero-Leakage Integrity**: All operating thresholds were locked on validation splits with zero test split leakage. DeLong and Wilson 95% confidence intervals are reported for all metrics.
