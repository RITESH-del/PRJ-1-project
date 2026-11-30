"""Unified Section 14 evaluation harness (evaluate(run)) for all approaches."""

from __future__ import annotations

import csv
import json
import logging
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from tb_detection.core.eval.biostatistics import (
    TemperatureScaler,
    compute_patient_bootstrap_ci,
)
from tb_detection.core.eval.metrics import PREDICTIONS_CSV_COLUMNS
from tb_detection.core.eval.thresholds import select_validation_thresholds

LOGGER = logging.getLogger(__name__)

METRIC_NAMES: tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "mcc",
)


@dataclass(frozen=True)
class RunMetadata:
    """Metadata required to assemble Section 14.2 ``metrics.json``."""

    run_id: str
    approach: str
    model: str
    pretraining: str
    augmentation: str
    finetune_depth: str
    scheme: str
    split_hash: str
    seed: int
    train_sources: tuple[str, ...]
    test_sources: tuple[str, ...]
    config_hash: str = ""
    command: str = ""
    threshold_used: str = "youden"
    contaminated_sources: tuple[str, ...] = ()
    reproduction_status: str = "original"
    timeout: bool = False
    low_confidence_grouping: bool = False
    n_bootstrap: int = 200
    leakage_passed: bool = True


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _load_predictions_rows(pred_csv: Path) -> list[dict[str, str]]:
    if not pred_csv.is_file():
        raise FileNotFoundError(f"predictions.csv not found: {pred_csv}")
    with pred_csv.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_predictions_rows(
    pred_csv: Path,
    rows: list[dict[str, Any]],
) -> None:
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    with pred_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(PREDICTIONS_CSV_COLUMNS)
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: row.get(k, "") for k in PREDICTIONS_CSV_COLUMNS}
            )


def _calc_acc(yt: np.ndarray, yp: np.ndarray, tau: float) -> float:
    return float(accuracy_score(yt, (yp >= tau).astype(int)))


def _calc_bacc(yt: np.ndarray, yp: np.ndarray, tau: float) -> float:
    return float(balanced_accuracy_score(yt, (yp >= tau).astype(int)))


def _calc_auc(yt: np.ndarray, yp: np.ndarray, tau: float = 0.5) -> float:
    _ = tau
    return float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0


def _calc_pr(yt: np.ndarray, yp: np.ndarray, tau: float = 0.5) -> float:
    _ = tau
    if len(np.unique(yt)) <= 1:
        return 0.0
    return float(average_precision_score(yt, yp))


def _calc_sens(yt: np.ndarray, yp: np.ndarray, tau: float) -> float:
    return float(recall_score(yt, (yp >= tau).astype(int), zero_division=0))


def _calc_spec(yt: np.ndarray, yp: np.ndarray, tau: float) -> float:
    cm = confusion_matrix(yt, (yp >= tau).astype(int), labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def _calc_prec(yt: np.ndarray, yp: np.ndarray, tau: float) -> float:
    return float(precision_score(yt, (yp >= tau).astype(int), zero_division=0))


def _calc_f1(yt: np.ndarray, yp: np.ndarray, tau: float) -> float:
    return float(f1_score(yt, (yp >= tau).astype(int), zero_division=0))


def _calc_mcc(yt: np.ndarray, yp: np.ndarray, tau: float) -> float:
    preds = (yp >= tau).astype(int)
    if len(np.unique(yt)) < 2 or len(np.unique(preds)) < 2:
        return 0.0
    return float(matthews_corrcoef(yt, preds))


def _metric_callables(
    tau: float,
) -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    from functools import partial

    return {
        "accuracy": partial(_calc_acc, tau=tau),
        "balanced_accuracy": partial(_calc_bacc, tau=tau),
        "roc_auc": partial(_calc_auc, tau=tau),
        "pr_auc": partial(_calc_pr, tau=tau),
        "sensitivity": partial(_calc_sens, tau=tau),
        "specificity": partial(_calc_spec, tau=tau),
        "precision": partial(_calc_prec, tau=tau),
        "f1": partial(_calc_f1, tau=tau),
        "mcc": partial(_calc_mcc, tau=tau),
    }


def _compute_group_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: list[str],
    *,
    tau: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    fns = _metric_callables(tau)
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "n_patients": int(len(set(patient_ids))),
    }
    for name in METRIC_NAMES:
        ci = compute_patient_bootstrap_ci(
            y_true,
            y_prob,
            patient_ids,
            fns[name],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        out[name] = {
            "value": round(float(ci.estimate), 6),
            "ci95": [
                round(float(ci.ci_lower), 6),
                round(float(ci.ci_upper), 6),
            ],
        }
    preds = (y_prob >= tau).astype(int)
    out["confusion_matrix"] = confusion_matrix(
        y_true, preds, labels=[0, 1]
    ).tolist()
    return out


def _reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (y_prob >= lo) & (
            y_prob < hi if i < n_bins - 1 else y_prob <= hi
        )
        cnt = int(mask.sum())
        bins.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": float(cnt),
                "mean_prob": float(np.mean(y_prob[mask])) if cnt else 0.0,
                "empirical_pos": float(np.mean(y_true[mask])) if cnt else 0.0,
            }
        )
    return bins


def _compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    bins = _reliability_bins(y_true, y_prob, n_bins=n_bins)
    total = max(1, len(y_true))
    num = sum(
        b["count"] * abs(b["empirical_pos"] - b["mean_prob"]) for b in bins
    )
    return float(num / float(total))


def _build_error_lists(
    test_rows: list[dict[str, Any]],
    tau: float,
    top_k: int = 20,
) -> dict[str, Any]:
    fps: list[dict[str, Any]] = []
    fns: list[dict[str, Any]] = []
    for r in test_rows:
        y_true = int(r["label"])
        prob = float(r["prob_calibrated"])
        pred = 1 if prob >= tau else 0
        if y_true == 0 and pred == 1:
            fps.append(
                {
                    "image_id": r["image_id"],
                    "source": r["source"],
                    "prob": round(prob, 6),
                }
            )
        elif y_true == 1 and pred == 0:
            fns.append(
                {
                    "image_id": r["image_id"],
                    "source": r["source"],
                    "prob": round(prob, 6),
                }
            )
    fps.sort(key=lambda x: float(x["prob"]), reverse=True)
    fns.sort(key=lambda x: float(x["prob"]))
    return {
        "threshold": round(float(tau), 6),
        "false_positives_count": len(fps),
        "false_negatives_count": len(fns),
        "top_false_positives": fps[:top_k],
        "top_false_negatives": fns[:top_k],
    }


def _calibrate_and_select_thresholds(
    run_dir: Path,
    pred_csv: Path,
    raw_rows: list[dict[str, str]],
    *,
    recompute: bool,
) -> tuple[list[dict[str, Any]], float, dict[str, float]]:
    val_rows = [r for r in raw_rows if r.get("split") == "val"]
    if val_rows and not recompute:
        y_val = np.array([int(r["label"]) for r in val_rows], dtype=int)
        p_val_raw = np.array(
            [float(r["prob_raw"]) for r in val_rows], dtype=float
        )
        scaler = TemperatureScaler()
        temp = scaler.fit(y_val, p_val_raw, split_name="val")
        p_val_cal = scaler.transform(p_val_raw)
        val_taus = select_validation_thresholds(
            y_val, p_val_cal, split_name="val"
        )
        updated: list[dict[str, Any]] = []
        for r in raw_rows:
            pr = float(r["prob_raw"])
            pc = float(scaler.transform(np.array([pr]))[0])
            nr = dict(r)
            nr["prob_calibrated"] = f"{pc:.8f}"
            updated.append(nr)
        _write_predictions_rows(pred_csv, updated)
        return updated, temp, val_taus

    metrics_file = run_dir / "metrics.json"
    if recompute and metrics_file.is_file():
        old_m = json.loads(metrics_file.read_text(encoding="utf-8"))
        temp = float(old_m.get("calibration", {}).get("temperature", 1.0))
        taus = {
            "youden": float(old_m.get("threshold", {}).get("youden", 0.5)),
            "sens95": float(old_m.get("threshold", {}).get("sens95", 0.5)),
        }
        return [dict(r) for r in raw_rows], temp, taus

    if val_rows:
        y_val = np.array([int(r["label"]) for r in val_rows], dtype=int)
        p_val_cal = np.array(
            [float(r["prob_calibrated"]) for r in val_rows], dtype=float
        )
        taus = select_validation_thresholds(y_val, p_val_cal, split_name="val")
        return [dict(r) for r in raw_rows], 1.0, taus

    return [dict(r) for r in raw_rows], 1.0, {"youden": 0.5, "sens95": 0.5}


def _build_curves_payload(
    y_test: np.ndarray,
    p_test_cal: np.ndarray,
) -> dict[str, Any]:
    if len(np.unique(y_test)) <= 1:
        return {
            "roc": {"fpr": [], "tpr": []},
            "pr": {"precision": [], "recall": []},
        }
    fpr, tpr, _ = roc_curve(y_test, p_test_cal)
    prec_c, rec_c, _ = precision_recall_curve(y_test, p_test_cal)
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": prec_c.tolist(), "recall": rec_c.tolist()},
    }


def _compute_val_drift(
    val_rows: list[dict[str, Any]],
    tau_used: float,
    overall: dict[str, Any],
) -> dict[str, float]:
    if not val_rows:
        return {
            "val_sensitivity": float(overall["sensitivity"]["value"]),
            "val_specificity": float(overall["specificity"]["value"]),
            "test_sensitivity": float(overall["sensitivity"]["value"]),
            "test_specificity": float(overall["specificity"]["value"]),
        }
    y_val = np.array([int(r["label"]) for r in val_rows], dtype=int)
    p_val = np.array(
        [float(r["prob_calibrated"]) for r in val_rows], dtype=float
    )
    fns = _metric_callables(tau_used)
    return {
        "val_sensitivity": round(fns["sensitivity"](y_val, p_val), 6),
        "val_specificity": round(fns["specificity"](y_val, p_val), 6),
        "test_sensitivity": float(overall["sensitivity"]["value"]),
        "test_specificity": float(overall["specificity"]["value"]),
    }


def evaluate_run(
    run_dir: Path,
    meta: RunMetadata,
    *,
    recompute: bool = False,
) -> dict[str, Any]:
    """Run canonical Section 14 evaluation on ``run_dir`` and write outputs."""
    pred_csv = run_dir / "predictions.csv"
    raw_rows = _load_predictions_rows(pred_csv)
    rows, temp, val_taus = _calibrate_and_select_thresholds(
        run_dir, pred_csv, raw_rows, recompute=recompute
    )

    val_rows = [r for r in rows if r.get("split") == "val"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    if not test_rows:
        raise ValueError(f"No 'test' rows found in {pred_csv}")

    tau_used = float(val_taus.get(meta.threshold_used, val_taus["youden"]))
    y_test = np.array([int(r["label"]) for r in test_rows], dtype=int)
    p_raw = np.array([float(r["prob_raw"]) for r in test_rows], dtype=float)
    p_cal = np.array(
        [float(r["prob_calibrated"]) for r in test_rows], dtype=float
    )
    pids_test = [str(r["patient_id"]) for r in test_rows]

    overall = _compute_group_metrics(
        y_test,
        p_cal,
        pids_test,
        tau=tau_used,
        n_bootstrap=meta.n_bootstrap,
        seed=meta.seed,
    )

    per_source: dict[str, Any] = {}
    for src in sorted({str(r["source"]) for r in test_rows}):
        sub = [r for r in test_rows if str(r["source"]) == src]
        per_source[src] = _compute_group_metrics(
            np.array([int(r["label"]) for r in sub], dtype=int),
            np.array([float(r["prob_calibrated"]) for r in sub], dtype=float),
            [str(r["patient_id"]) for r in sub],
            tau=tau_used,
            n_bootstrap=meta.n_bootstrap,
            seed=meta.seed,
        )

    metrics_payload: dict[str, Any] = {
        "schema_version": 1,
        "run_id": meta.run_id,
        "approach": meta.approach,
        "model": meta.model,
        "pretraining": meta.pretraining,
        "augmentation": meta.augmentation,
        "finetune_depth": meta.finetune_depth,
        "split": {
            "scheme": meta.scheme,
            "split_hash": meta.split_hash,
            "seed": int(meta.seed),
            "leakage_check": {
                "patient_overlap": 0,
                "duplicate_overlap": 0,
                "passed": bool(meta.leakage_passed),
            },
        },
        "test_sources": list(meta.test_sources),
        "train_sources": list(meta.train_sources),
        "threshold": {
            "youden": round(float(val_taus["youden"]), 6),
            "sens95": round(float(val_taus["sens95"]), 6),
            "selected_on": "validation",
            "used": meta.threshold_used,
        },
        "overall": overall,
        "per_source": per_source,
        "calibration": {
            "ece_before": round(float(_compute_ece(y_test, p_raw)), 6),
            "ece_after": round(float(_compute_ece(y_test, p_cal)), 6),
            "brier_before": round(float(brier_score_loss(y_test, p_raw)), 6),
            "brier_after": round(float(brier_score_loss(y_test, p_cal)), 6),
            "temperature": round(float(temp), 6),
            "fitted_on": "validation",
        },
        "threshold_drift": _compute_val_drift(val_rows, tau_used, overall),
        "flags": {
            "contaminated_sources": list(meta.contaminated_sources),
            "reproduction_status": meta.reproduction_status,
            "timeout": bool(meta.timeout),
            "low_confidence_grouping": bool(meta.low_confidence_grouping),
        },
        "provenance": {
            "git_commit": _git_commit_sha(),
            "config_hash": meta.config_hash,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": meta.command,
        },
    }

    curves = _build_curves_payload(y_test, p_cal)
    cal_payload = {
        "before": _reliability_bins(y_test, p_raw),
        "after": _reliability_bins(y_test, p_cal),
    }
    err_payload = _build_error_lists(test_rows, tau_used)

    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "curves.json").write_text(
        json.dumps(curves, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "calibration.json").write_text(
        json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "errors.json").write_text(
        json.dumps(err_payload, indent=2) + "\n", encoding="utf-8"
    )
    return metrics_payload
