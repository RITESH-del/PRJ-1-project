# DINOv2 Tuberculosis Detection - Test Evaluation Report

- **Model Architecture**: `facebook/dinov2-small`
- **Evaluation Split**: `test`
- **Total Samples**: 1170

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.9846 (98.46%) |
| **Precision (TB)** | 0.9863 |
| **Recall / Sensitivity (TB)** | 0.9829 |
| **Specificity (Normal)** | 0.9863 |
| **F1-Score** | 0.9846 |
| **ROC-AUC** | 0.9990 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 578 (TN) | 8 (FP) | 586 |
| **True TB** | 10 (FN) | 574 (TP) | 584 |
| **Total Predicted** | 588 | 582 | 1170 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.98      0.99      0.98       586
          TB       0.99      0.98      0.98       584

    accuracy                           0.98      1170
   macro avg       0.98      0.98      0.98      1170
weighted avg       0.98      0.98      0.98      1170

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_dinov2_test.png`
- ROC Curve: `figures/roc_curve_dinov2_test.png`
- Training Curves: `figures/training_curves_dinov2.png`
