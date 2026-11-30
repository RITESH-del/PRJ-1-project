# convnext_tiny Tuberculosis Detection - Test Evaluation Report

- **Model Architecture**: `convnext_tiny`
- **Evaluation Split**: `test`
- **Total Samples**: 1170

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.9795 (97.95%) |
| **Precision (TB)** | 0.9878 |
| **Recall / Sensitivity (TB)** | 0.9709 |
| **Specificity (Normal)** | 0.9881 |
| **F1-Score** | 0.9793 |
| **ROC-AUC** | 0.9966 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 579 (TN) | 7 (FP) | 586 |
| **True TB** | 17 (FN) | 567 (TP) | 584 |
| **Total Predicted** | 596 | 574 | 1170 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.97      0.99      0.98       586
          TB       0.99      0.97      0.98       584

    accuracy                           0.98      1170
   macro avg       0.98      0.98      0.98      1170
weighted avg       0.98      0.98      0.98      1170

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_convnext_tiny_test.png`
- ROC Curve: `figures/roc_curve_convnext_tiny_test.png`
- Training Curves: `figures/training_curves_convnext_tiny.png`
