# LOHO FOLD_1 Report (Target: NIH)

- **Target Unseen Hospital**: nih
- **Held-Out Sample Count**: 7000
- **Model Backbone**: facebook/dinov2-base
- **Locked Threshold**: 0.5731 (Calibrated on Val Split)

## Key Diagnostic Metrics

| Metric | Point Estimate | 95% Confidence Interval | Clinical |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | **68.37%** | [67.10%, 69.64%] (DeLong) | DEFICIT |
| **Sensitivity** | **81.03%** | [79.70%, 82.29%] (Wilson) | DEFICIT |
| **Specificity** | **37.46%** | [35.87%, 39.07%] (Wilson) | DEFICIT |
| **Precision** | **56.44%** | [55.06%, 57.80%] (Wilson) | DEFICIT |
| **Accuracy** | **59.24%** | [58.09%, 60.39%] (Wilson) | DEFICIT |
| **F1-Score** | **0.6653** | — | DEFICIT |

## Calibration & Clinical Readiness
- **Expected Calibration Error (ECE)**: 16.65%
- **Brier Score**: 0.2489
- **WHO TPP Triage Compliant**: False
