# DenseNet121 Tuberculosis Detection - Test Evaluation Report

- **Model Architecture**: `densenet121`
- **Evaluation Split**: `test`
- **Total Samples**: 1170

## Summary Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.9530 (95.30%) |
| **Precision (TB)** | 0.9219 |
| **Recall / Sensitivity (TB)** | 0.9897 |
| **Specificity (Normal)** | 0.9164 |
| **F1-Score** | 0.9546 |
| **ROC-AUC** | 0.9967 |

## Confusion Matrix

| | Predicted Normal | Predicted TB | Total True |
|---|---|---|---|
| **True Normal** | 537 (TN) | 49 (FP) | 586 |
| **True TB** | 6 (FN) | 578 (TP) | 584 |
| **Total Predicted** | 543 | 627 | 1170 |

## Classification Breakdown

```text
              precision    recall  f1-score   support

      Normal       0.99      0.92      0.95       586
          TB       0.92      0.99      0.95       584

    accuracy                           0.95      1170
   macro avg       0.96      0.95      0.95      1170
weighted avg       0.96      0.95      0.95      1170

```
## Visualizations

- Confusion Matrix: `figures/confusion_matrix_densenet121_test.png`
- ROC Curve: `figures/roc_curve_densenet121_test.png`
- Training Curves: `figures/training_curves_densenet121.png`
