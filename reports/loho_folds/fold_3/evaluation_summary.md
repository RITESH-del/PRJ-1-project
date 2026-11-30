# LOHO FOLD_3 Report (Target: MONTGOMERY)

- **Target Unseen Hospital**: montgomery
- **Held-Out Sample Count**: 138
- **Model Backbone**: facebook/dinov2-base
- **Locked Threshold**: 0.5956 (Calibrated on Val Split)

## Key Diagnostic Metrics

| Metric | Point Estimate | 95% Confidence Interval | Clinical |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | **68.36%** | [59.82%, 76.90%] (DeLong) | DEFICIT |
| **Sensitivity** | **53.45%** | [40.80%, 65.67%] (Wilson) | DEFICIT |
| **Specificity** | **67.50%** | [56.64%, 76.76%] (Wilson) | DEFICIT |
| **Precision** | **54.39%** | [41.59%, 66.63%] (Wilson) | DEFICIT |
| **Accuracy** | **61.59%** | [53.27%, 69.29%] (Wilson) | DEFICIT |
| **F1-Score** | **0.5391** | — | DEFICIT |

## Calibration & Clinical Readiness
- **Expected Calibration Error (ECE)**: 19.47%
- **Brier Score**: 0.2487
- **WHO TPP Triage Compliant**: False
