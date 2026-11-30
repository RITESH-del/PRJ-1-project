"""Validation-only clinical threshold selection and test-split locking."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import roc_curve

LOGGER = logging.getLogger(__name__)

FORBIDDEN_TUNING_SPLITS: frozenset[str] = frozenset(
    {
        "test",
        "test_set",
        "testing",
        "holdout",
        "hold_out",
        "held_out",
        "external_test",
        "unseen_test",
        "ood_test",
        "shenzen_test",
        "shenzhen_test",
    }
)


class DataLeakageError(RuntimeError):
    """Raised when a test/holdout split is accessed for threshold tuning."""


def assert_no_test_leakage(
    split_name: str,
    action: str = "threshold tuning",
) -> None:
    """Verify that ``split_name`` is not a held-out test cohort."""
    clean_split = split_name.strip().lower()
    if clean_split in FORBIDDEN_TUNING_SPLITS or "test" in clean_split:
        msg = (
            f"CRITICAL DATA LEAKAGE VETO: Attempted {action} on forbidden "
            f"split '{split_name}'. Decisions, thresholds, and ensemble "
            "weights must strictly be tuned on 'train' or 'val' splits."
        )
        LOGGER.error(msg)
        raise DataLeakageError(msg)


def find_clinical_operating_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    method: str = "youden",
    target_sensitivity: float = 0.90,
    *,
    split_name: str = "val",
) -> float:
    """Find clinical operating threshold on validation data only."""
    assert_no_test_leakage(split_name, action="threshold tuning")
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    if method == "youden":
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        tau = float(thresholds[best_idx])
        return float(np.clip(tau, 0.0, 1.0))
    if method in ("triage", "who_tpp", "sens95"):
        idxs = np.where(tpr >= target_sensitivity)[0]
        if len(idxs) > 0:
            tau = float(thresholds[idxs[0]])
            return float(np.clip(tau, 0.0, 1.0))
        return 0.5
    return 0.5


def select_validation_thresholds(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    *,
    split_name: str = "val",
) -> dict[str, float]:
    """Select Youden and 95%-sensitivity thresholds strictly on validation."""
    assert_no_test_leakage(split_name, action="threshold tuning")
    return {
        "youden": find_clinical_operating_threshold(
            y_val_true, y_val_prob, method="youden", split_name=split_name
        ),
        "sens95": find_clinical_operating_threshold(
            y_val_true,
            y_val_prob,
            method="sens95",
            target_sensitivity=0.95,
            split_name=split_name,
        ),
    }


def calculate_tuning_score(
    criterion: str,
    sens: float,
    spec: float,
    acc: float,
    f1: float,
    target_sens: float,
) -> float:
    """Compute scalar objective for threshold grid search."""
    if criterion == "youden":
        return sens + spec - 1.0
    if criterion in ("who_tpp", "triage"):
        if sens >= target_sens:
            return 10.0 + spec
        return sens
    if criterion == "f1":
        return f1
    if criterion == "accuracy":
        return acc
    return sens + spec - 1.0


def evaluate_threshold_grid(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    *,
    split_name: str = "val",
    criterion: str = "youden",
    target_sensitivity: float = 0.90,
    steps: int = 161,
) -> tuple[float, dict[str, Any]]:
    """Search optimal threshold on validation split only."""
    from sklearn.metrics import confusion_matrix

    assert_no_test_leakage(split_name, action="threshold tuning")
    y_true = np.asarray(y_val_true, dtype=int)
    y_prob = np.asarray(y_val_prob, dtype=float)
    grid = np.linspace(0.05, 0.95, steps)

    best_tau = 0.50
    best_score = -1e9
    best_metrics: dict[str, Any] = {}

    for tau in grid:
        preds = (y_prob >= tau).astype(int)
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        fn, tp = int(cm[1, 0]), int(cm[1, 1])

        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        acc = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = (
            float(2.0 * prec * sens / (prec + sens))
            if (prec + sens) > 0
            else 0.0
        )

        score = calculate_tuning_score(
            criterion, sens, spec, acc, f1, target_sensitivity
        )
        if score > best_score:
            best_score = score
            best_tau = float(tau)
            best_metrics = {
                "threshold": round(best_tau, 4),
                "sensitivity": round(sens, 4),
                "specificity": round(spec, 4),
                "accuracy": round(acc, 4),
                "f1_score": round(f1, 4),
                "who_tpp_compliant": (sens >= 0.90 and spec >= 0.70),
            }
    return best_tau, best_metrics
