# DINOv2 Tuberculosis Detection - Test Evaluation Report

- **Model Architecture**: `facebook/dinov2-small`
- **Evaluation Split**: `test`
- **Total Samples**: 1170

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.9761 (97.61%) |
| **Precision (TB)** | 0.9728 |
| **Recall / Sensitivity (TB)** | 0.9795 |
| **Specificity (Normal)** | 0.9727 |
| **F1-Score** | 0.9761 |
| **ROC-AUC** | 0.9974 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 570 (TN) | 16 (FP) | 586 |
| **True TB** | 12 (FN) | 572 (TP) | 584 |
| **Total Predicted** | 582 | 588 | 1170 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.98      0.97      0.98       586
          TB       0.97      0.98      0.98       584

    accuracy                           0.98      1170
   macro avg       0.98      0.98      0.98      1170
weighted avg       0.98      0.98      0.98      1170

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_dinov2_test.png`
- ROC Curve: `figures/roc_curve_dinov2_test.png`
- Training Curves: `figures/training_curves_dinov2.png`
