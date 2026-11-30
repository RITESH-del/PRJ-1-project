# DINOv2 Tuberculosis Detection - Val Evaluation Report

- **Model Architecture**: `facebook/dinov2-small`
- **Evaluation Split**: `val`
- **Total Samples**: 1071

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.9869 (98.69%) |
| **Precision (TB)** | 0.9887 |
| **Recall / Sensitivity (TB)** | 0.9850 |
| **Specificity (Normal)** | 0.9888 |
| **F1-Score** | 0.9869 |
| **ROC-AUC** | 0.9994 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 531 (TN) | 6 (FP) | 537 |
| **True TB** | 8 (FN) | 526 (TP) | 534 |
| **Total Predicted** | 539 | 532 | 1071 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.99      0.99      0.99       537
          TB       0.99      0.99      0.99       534

    accuracy                           0.99      1071
   macro avg       0.99      0.99      0.99      1071
weighted avg       0.99      0.99      0.99      1071

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_dinov2_val.png`
- ROC Curve: `figures/roc_curve_dinov2_val.png`
- Training Curves: `figures/training_curves_dinov2.png`
