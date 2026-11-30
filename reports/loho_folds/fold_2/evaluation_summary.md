# LOHO FOLD_2 Report (Target: SHENZHEN)

- **Target Unseen Hospital**: shenzhen
- **Held-Out Sample Count**: 662
- **Model Backbone**: facebook/dinov2-base
- **Locked Threshold**: 0.4044 (Calibrated on Val Split)

## Key Diagnostic Metrics

| Metric | Point Estimate | 95% Confidence Interval | Clinical |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | **60.82%** | [56.59%, 65.04%] (DeLong) | DEFICIT |
| **Sensitivity** | **76.49%** | [71.67%, 80.71%] (Wilson) | DEFICIT |
| **Specificity** | **39.57%** | [34.41%, 44.97%] (Wilson) | DEFICIT |
| **Precision** | **56.61%** | [52.01%, 61.09%] (Wilson) | DEFICIT |
| **Accuracy** | **58.31%** | [54.51%, 62.01%] (Wilson) | DEFICIT |
| **F1-Score** | **0.6506** | — | DEFICIT |

## Calibration & Clinical Readiness
- **Expected Calibration Error (ECE)**: 13.45%
- **Brier Score**: 0.2567
- **WHO TPP Triage Compliant**: False
