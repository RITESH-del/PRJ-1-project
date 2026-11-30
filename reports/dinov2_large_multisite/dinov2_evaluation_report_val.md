# DINOv2 Tuberculosis Detection - Val Evaluation Report

- **Model Architecture**: `facebook/dinov2-large`
- **Evaluation Split**: `val`
- **Total Samples**: 1170

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.9863 (98.63%) |
| **Precision (TB)** | 0.9913 |
| **Recall / Sensitivity (TB)** | 0.9812 |
| **Specificity (Normal)** | 0.9915 |
| **F1-Score** | 0.9862 |
| **ROC-AUC** | 0.9988 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 581 (TN) | 5 (FP) | 586 |
| **True TB** | 11 (FN) | 573 (TP) | 584 |
| **Total Predicted** | 592 | 578 | 1170 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.98      0.99      0.99       586
          TB       0.99      0.98      0.99       584

    accuracy                           0.99      1170
   macro avg       0.99      0.99      0.99      1170
weighted avg       0.99      0.99      0.99      1170

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_dinov2_val.png`
- ROC Curve: `figures/roc_curve_dinov2_val.png`
- Training Curves: `figures/training_curves_dinov2.png`
