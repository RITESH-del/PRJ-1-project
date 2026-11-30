# DINOv2 Tuberculosis Detection - Val Evaluation Report

- **Model Architecture**: `facebook/dinov2-base`
- **Evaluation Split**: `val`
- **Total Samples**: 1170

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.9872 (98.72%) |
| **Precision (TB)** | 0.9863 |
| **Recall / Sensitivity (TB)** | 0.9880 |
| **Specificity (Normal)** | 0.9863 |
| **F1-Score** | 0.9872 |
| **ROC-AUC** | 0.9991 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 578 (TN) | 8 (FP) | 586 |
| **True TB** | 7 (FN) | 577 (TP) | 584 |
| **Total Predicted** | 585 | 585 | 1170 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.99      0.99      0.99       586
          TB       0.99      0.99      0.99       584

    accuracy                           0.99      1170
   macro avg       0.99      0.99      0.99      1170
weighted avg       0.99      0.99      0.99      1170

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_dinov2_val.png`
- ROC Curve: `figures/roc_curve_dinov2_val.png`
- Training Curves: `figures/training_curves_dinov2.png`
