# De-Confounded Multi-Model Ensemble Evaluation Report

## Executive Summary

- **Evaluation Cohort**: Shenzhen No. 3 People's Hospital (Held-Out)
- **Cohort Size**: 662 chest radiographs (326 Normal, 336 TB)
- **Preprocessing Strategy**: Strict lung-field isolation, per-image lung Z-score normalization, high-pass edge, and CLAHE
- **Ensemble Architecture**: 1 models via MEAN weighting
- **Multi-Scale TTA**: Scales [224] with horizontal flip
- **Ensemble ROC-AUC**: **0.5743** (57.43%)

## Diagnostic Operating Points

| Operating Point | Threshold | Accuracy | Sensitivity | Specificity | Precision | F1-Score | Errors (FN / FP) |
|---|---|---|---|---|---|---|---|
| **Standard Cutoff** | 0.500 | 55.44% | 40.48% | 70.86% | 58.87% | 0.4797 | 295 (200 FN / 95 FP) |
| **Peak Accuracy** | 0.187 | 56.50% | 71.43% | 41.10% | 55.56% | 0.6250 | 288 (96 FN / 192 FP) |
| **Youden Index (J)** | 0.487 | 56.34% | 42.56% | 70.55% | 59.83% | 0.4974 | 289 (193 FN / 96 FP) |
| **WHO TPP Triage** | 0.500 | 55.44% | 40.48% | 70.86% | 58.87% | 0.4797 | 295 (200 FN / 95 FP) |

## Confusion Matrix (Peak Accuracy)

```text
             Pred Normal  Pred TB
True Normal:     134        192
True TB:          96        240
```

## Individual Model Standalone Performance

| Model Name | Standalone AUC | Acc @ 0.50 | Peak Acc | Peak Tau |
|---|---|---|---|---|
| `dinov2_deconfounded_loho` | 0.5743 | 55.44% | 56.50% | 0.187 |

## Discordant Boundary Analysis

Top False Negatives (actual TB with lowest risk score):
- `CHNCXR_0594_1.png`: Prob = 0.1821 (Margin: 0.0049)
- `CHNCXR_0483_1.png`: Prob = 0.1809 (Margin: 0.0061)
- `CHNCXR_0334_1.png`: Prob = 0.1799 (Margin: 0.0071)
- `CHNCXR_0371_1.png`: Prob = 0.1785 (Margin: 0.0085)
- `CHNCXR_0341_1.png`: Prob = 0.1771 (Margin: 0.0099)

Top False Positives (actual Normal with highest risk score):
- `CHNCXR_0007_0.png`: Prob = 0.1885 (Margin: 0.0015)
- `CHNCXR_0137_0.png`: Prob = 0.1918 (Margin: 0.0048)
- `CHNCXR_0283_0.png`: Prob = 0.1969 (Margin: 0.0099)
- `CHNCXR_0317_0.png`: Prob = 0.1984 (Margin: 0.0114)
- `CHNCXR_0004_0.png`: Prob = 0.2095 (Margin: 0.0225)

## Clinical Notice

> This model and evaluation pipeline are designed strictly for
> investigational computer-aided detection (CAD) research.
> They do not constitute automated clinical diagnosis or
> replace expert radiological consultation.

