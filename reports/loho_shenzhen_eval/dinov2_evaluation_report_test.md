# DINOv2 Tuberculosis Detection - Test Evaluation Report

- **Model Architecture**: `facebook/dinov2-small`
- **Evaluation Split**: `test`
- **Total Samples**: 662

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.7175 (71.75%) |
| **Precision (TB)** | 0.7459 |
| **Recall / Sensitivity (TB)** | 0.6726 |
| **Specificity (Normal)** | 0.7638 |
| **F1-Score** | 0.7074 |
| **ROC-AUC** | 0.7893 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 249 (TN) | 77 (FP) | 326 |
| **True TB** | 110 (FN) | 226 (TP) | 336 |
| **Total Predicted** | 359 | 303 | 662 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.69      0.76      0.73       326
          TB       0.75      0.67      0.71       336

    accuracy                           0.72       662
   macro avg       0.72      0.72      0.72       662
weighted avg       0.72      0.72      0.72       662

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_dinov2_test.png`
- ROC Curve: `figures/roc_curve_dinov2_test.png`
