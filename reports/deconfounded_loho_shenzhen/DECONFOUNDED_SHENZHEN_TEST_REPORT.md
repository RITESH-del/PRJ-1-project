# De-Confounded Strict LOHO Evaluation Report - Shenzhen Test Set

- **Training Cohort**: 100% NIH Clinical Center + Montgomery County DHHS (7,021 images)
- **Test Cohort**: 100% Shenzhen No. 3 People's Hospital (662 images)
- **De-Confounding Interventions**: Strict lung masking + Per-image Z-score + Multi-channel edge/CLAHE
- **ROC-AUC**: **0.5743** (57.43%)

## Performance Comparison

| Evaluation Point | Threshold | Accuracy | Sensitivity (TB) | Specificity (Normal) | F1-Score |
|---|---|---|---|---|---|
| **Standard Cutoff** | 0.500 | 55.44% | 40.48% | 70.86% | 0.4797 |
| **Optimal Peak Point** | 0.160 | 56.34% | 75.60% | 36.50% | 0.6374 |
| **WHO TPP Triage** | 0.070 | 54.38% | 90.18% | 17.48% | 0.6674 |

## Confusion Matrix (Optimal Point)

```text
True Normal: 119 TN, 207 FP
True TB:     82 FN, 254 TP
```
