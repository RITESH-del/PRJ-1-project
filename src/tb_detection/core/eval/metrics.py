"""Leak-free evaluation metrics, predictions.csv IO, and reporting."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from tb_detection.core.data.patient import (
    anonymize_patient_id,
    parse_patient_id,
    resolve_patient_namespace,
)
from tb_detection.core.models.registry import (
    ID_TO_LABEL,
    LABEL_TO_ID,
)
from tb_detection.core.models.tta import TTAConfig, predict_batch_with_tta
from tb_detection.core.transforms.pipeline import (
    apply_transform_mode,
    resolve_transform_mode,
)

LOGGER = logging.getLogger(__name__)

PREDICTIONS_CSV_COLUMNS: tuple[str, ...] = (
    "image_id",
    "source",
    "patient_id",
    "split",
    "label",
    "prob_raw",
    "prob_calibrated",
    "fold_or_seed",
)


def _evaluate_locked_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tau: float,
) -> dict[str, Any]:
    preds = (y_prob >= tau).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    return {
        "threshold": float(tau),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "sensitivity": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "mcc": (
            float(matthews_corrcoef(y_true, preds))
            if len(np.unique(y_true)) > 1
            else 0.0
        ),
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    *,
    locked_thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute binary classification metrics without test threshold tuning."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    y_s = np.asarray(y_prob, dtype=float)

    acc = float(accuracy_score(y_t, y_p))
    bal_acc = float(balanced_accuracy_score(y_t, y_p))
    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))
    f1 = float(f1_score(y_t, y_p, zero_division=0))
    mcc = (
        float(matthews_corrcoef(y_t, y_p))
        if len(np.unique(y_t)) > 1 and len(np.unique(y_p)) > 1
        else 0.0
    )

    try:
        auc = float(roc_auc_score(y_t, y_s))
    except (ValueError, IndexError):
        auc = 0.0

    try:
        pr_auc = (
            float(average_precision_score(y_t, y_s))
            if len(np.unique(y_t)) > 1
            else 0.0
        )
    except (ValueError, IndexError):
        pr_auc = 0.0

    cm = confusion_matrix(y_t, y_p, labels=[0, 1]).tolist()
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    clf_rep = classification_report(
        y_t,
        y_p,
        labels=[0, 1],
        target_names=["Normal", "TB"],
        output_dict=True,
        zero_division=0,
    )

    clinical_points: dict[str, Any] = {}
    if locked_thresholds:
        for name, tau in locked_thresholds.items():
            clinical_points[name] = _evaluate_locked_threshold(
                y_t, y_s, float(tau)
            )

    return {
        "threshold": float(threshold),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": prec,
        "recall": rec,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "mcc": mcc,
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "classification_report": clf_rep,
        "sample_count": int(len(y_t)),
        "clinical_operating_points": clinical_points,
    }


def save_predictions_csv(
    output_path: Path,
    *,
    image_ids: Sequence[str],
    sources: Sequence[str],
    patient_ids: Sequence[str],
    split: str,
    labels: Sequence[int],
    probs_raw: Sequence[float],
    probs_calibrated: Sequence[float] | None = None,
    fold_or_seed: str | int = 42,
    anonymize_private: bool = False,
) -> Path:
    """Write Section 14.3 ``predictions.csv`` with canonical columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cal = probs_calibrated if probs_calibrated is not None else probs_raw
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(PREDICTIONS_CSV_COLUMNS)
        )
        writer.writeheader()
        for img_id, src, pid, lbl, p_raw, p_cal in zip(
            image_ids, sources, patient_ids, labels, probs_raw, cal
        ):
            safe_pid = (
                anonymize_patient_id(pid)
                if anonymize_private and src == "private"
                else pid
            )
            writer.writerow(
                {
                    "image_id": img_id,
                    "source": src,
                    "patient_id": safe_pid,
                    "split": split,
                    "label": int(lbl),
                    "prob_raw": f"{float(p_raw):.8f}",
                    "prob_calibrated": f"{float(p_cal):.8f}",
                    "fold_or_seed": str(fold_or_seed),
                }
            )
    return output_path


def recompute_metrics_from_predictions(
    predictions_csv: Path,
    *,
    threshold: float = 0.5,
    split: str | None = None,
    locked_thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Recompute overall and per-source metrics from ``predictions.csv``."""
    with predictions_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if split is not None:
        rows = [r for r in rows if r.get("split") == split]
    if not rows:
        raise ValueError(f"No prediction rows found in {predictions_csv}")

    y_true = np.array([int(r["label"]) for r in rows], dtype=int)
    y_prob = np.array([float(r["prob_calibrated"]) for r in rows], dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    overall = compute_metrics(
        y_true,
        y_pred,
        y_prob,
        threshold=threshold,
        locked_thresholds=locked_thresholds,
    )
    per_source: dict[str, Any] = {}
    sources = sorted({r.get("source", "unknown") for r in rows})
    for src in sources:
        idxs = [i for i, r in enumerate(rows) if r.get("source") == src]
        src_t = y_true[idxs]
        src_p = y_pred[idxs]
        src_s = y_prob[idxs]
        per_source[src] = compute_metrics(
            src_t,
            src_p,
            src_s,
            threshold=threshold,
            locked_thresholds=locked_thresholds,
        )
    overall["per_source"] = per_source
    return overall


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader[Any],
    device: torch.device,
    use_tta: bool = False,
    tta_config: TTAConfig | None = None,
    tta_scales: tuple[int, ...] = (480, 518, 560),
    tta_hflip: bool = True,
    tta_multi_crop: bool = False,
    *,
    threshold: float = 0.5,
    locked_thresholds: Mapping[str, float] | None = None,
    predictions_csv_path: Path | None = None,
    split_name: str = "test",
    fold_or_seed: str | int = 42,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on dataloader and compute leak-free metrics."""
    model.eval()
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs: list[float] = []
    all_paths: list[str] = []

    cfg: TTAConfig | None = None
    if use_tta:
        cfg = tta_config or TTAConfig(
            scales=tta_scales,
            hflip=tta_hflip,
            multi_crop=tta_multi_crop,
        )

    with torch.no_grad():
        for images, labels, paths in dataloader:
            images = images.to(device)
            if cfg is not None:
                probs, _ = predict_batch_with_tta(
                    model, images, config=cfg, device=device
                )
            else:
                outputs = model(pixel_values=images)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)

            tb_probs = probs[:, LABEL_TO_ID["TB"]].cpu().numpy()
            if threshold == 0.5:
                preds = torch.argmax(probs, dim=1).cpu().numpy()
            else:
                preds = (tb_probs >= threshold).astype(int)

            all_targets.extend(labels.numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(tb_probs.tolist())
            all_paths.extend(list(paths))

    y_true = np.array(all_targets, dtype=int)
    y_pred = np.array(all_preds, dtype=int)
    y_prob = np.array(all_probs, dtype=float)

    metrics = compute_metrics(
        y_true,
        y_pred,
        y_prob,
        threshold=threshold,
        locked_thresholds=locked_thresholds,
    )
    if cfg is not None:
        metrics["tta"] = {
            "enabled": True,
            "scales": list(cfg.scales),
            "hflip": cfg.hflip,
            "multi_crop": cfg.multi_crop,
            "crop_mode": cfg.crop_mode,
            "num_views": cfg.num_views,
            "aggregation": cfg.aggregation,
        }

    if predictions_csv_path is not None and all_paths:
        image_ids = [Path(p).name for p in all_paths]
        sources = [
            resolve_patient_namespace(Path(p).name, p) for p in all_paths
        ]
        patient_ids = [parse_patient_id(Path(p).name) for p in all_paths]
        save_predictions_csv(
            predictions_csv_path,
            image_ids=image_ids,
            sources=sources,
            patient_ids=patient_ids,
            split=split_name,
            labels=all_targets,
            probs_raw=all_probs,
            probs_calibrated=all_probs,
            fold_or_seed=fold_or_seed,
        )

    return metrics, y_true, y_pred, y_prob


def predict_image(
    model: nn.Module,
    image_path: Path | str,
    device: torch.device | None = None,
    target_size: tuple[int, int] | None = None,
    dual_representation: bool = True,
    use_tta: bool = False,
    tta_config: TTAConfig | None = None,
    tta_scales: tuple[int, ...] = (480, 518, 560),
    tta_hflip: bool = True,
    tta_multi_crop: bool = False,
    *,
    transform_mode: str | None = None,
    mask_mode: str | None = None,
) -> dict[str, Any]:
    """Classify a single chest X-ray image file."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not load image at {path}")

    if target_size is not None and image.shape != target_size:
        image = cv2.resize(
            image,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_AREA,
        )
    elif max(image.shape) > 518:
        image = cv2.resize(image, (518, 518), interpolation=cv2.INTER_AREA)

    eff_mode = resolve_transform_mode(
        transform_mode,
        dual_representation=dual_representation,
        mask_mode=mask_mode,
    )
    arr = apply_transform_mode(image, transform_mode=eff_mode, normalize=True)
    tensor = torch.from_numpy(arr).unsqueeze(0).float().to(device)

    cfg: TTAConfig | None = None
    if use_tta:
        cfg = tta_config or TTAConfig(
            scales=tta_scales,
            hflip=tta_hflip,
            multi_crop=tta_multi_crop,
        )

    model.eval()
    with torch.no_grad():
        if cfg is not None:
            probs_t, tta_meta = predict_batch_with_tta(
                model, tensor, config=cfg, device=device
            )
            probs = probs_t.squeeze(0).cpu().numpy()
        else:
            output = model(pixel_values=tensor)
            logits = output.logits if hasattr(output, "logits") else output
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            tta_meta = None
        pred_id = int(np.argmax(probs))

    pred_label = ID_TO_LABEL[pred_id]
    result: dict[str, Any] = {
        "image_path": str(path),
        "label": pred_label,
        "probability": float(probs[pred_id]),
        "probabilities": {
            "Normal": float(probs[LABEL_TO_ID["Normal"]]),
            "TB": float(probs[LABEL_TO_ID["TB"]]),
        },
        "transform_mode": eff_mode,
    }
    if tta_meta is not None:
        result["tta"] = tta_meta
    return result


def plot_confusion_matrix(
    cm: list[list[int]],
    output_path: Path,
    labels: tuple[str, ...] = ("Normal", "TB"),
) -> None:
    """Save confusion matrix heatmap plot."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(cm)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=12)

    thresh = cm_arr.max() / 2.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=14,
            )

    ax.set_title("Confusion Matrix", fontsize=14)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    auc_score: float,
) -> None:
    """Save ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2,
        label=f"ROC curve (AUC = {auc_score:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--")
    ax.set_xlim((0.0, 1.0))
    ax.set_ylim((0.0, 1.05))
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title("Receiver Operating Characteristic (ROC)", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_training_curves(
    history: dict[str, list[float]],
    output_path: Path,
) -> None:
    """Save training and validation loss/accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "s-", label="Val Loss")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training & Validation Loss", fontsize=13)
    ax1.legend()
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(epochs, history["train_acc"], "o-", label="Train Acc")
    ax2.plot(epochs, history["val_acc"], "s-", label="Val Acc")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("Training & Validation Accuracy", fontsize=13)
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_evaluation_report(
    metrics: dict[str, Any],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    history: dict[str, list[float]] | None = None,
    report_dir: Path | str = "reports",
    split_name: str = "test",
    model_name: str = "facebook/dinov2-small",
) -> Path:
    """Save evaluation JSON, Markdown report, and figures."""
    report_path = Path(report_dir)
    figures_path = report_path / "figures"
    report_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    model_slug = (
        "densenet121"
        if "densenet" in model_name.lower()
        else (
            "dinov2"
            if "dino" in model_name.lower()
            else model_name.split("/")[-1].replace("-", "_")
        )
    )
    display_title = (
        "DenseNet121"
        if "densenet" in model_name.lower()
        else "DINOv2" if "dino" in model_name.lower() else model_name
    )

    json_path = report_path / f"metrics_{model_slug}_{split_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(
        report_path / f"metrics_{split_name}.json", "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    cm_fig_path = (
        figures_path / f"confusion_matrix_{model_slug}_{split_name}.png"
    )
    plot_confusion_matrix(metrics["confusion_matrix"], cm_fig_path)
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        figures_path / f"confusion_matrix_{split_name}.png",
    )

    roc_fig_path = figures_path / f"roc_curve_{model_slug}_{split_name}.png"
    plot_roc_curve(y_true, y_prob, roc_fig_path, metrics["roc_auc"])
    plot_roc_curve(
        y_true,
        y_prob,
        figures_path / f"roc_curve_{split_name}.png",
        metrics["roc_auc"],
    )

    if history and history.get("train_loss"):
        history_fig_path = figures_path / f"training_curves_{model_slug}.png"
        plot_training_curves(history, history_fig_path)
        plot_training_curves(history, figures_path / "training_curves.png")

    md_path = report_path / f"{model_slug}_evaluation_report_{split_name}.md"
    cm = metrics["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    header = (
        f"# {display_title} Tuberculosis Detection - "
        f"{split_name.capitalize()} Evaluation Report"
    )
    acc_pct = metrics["accuracy"] * 100
    report_text = classification_report(
        y_true,
        (y_prob >= metrics.get("threshold", 0.5)).astype(int),
        target_names=["Normal", "TB"],
        zero_division=0,
    )

    lines = [
        header,
        "",
        f"- **Model Architecture**: `{model_name}`",
        f"- **Evaluation Split**: `{split_name}`",
        f"- **Total Samples**: {metrics['sample_count']}",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Accuracy** | {metrics['accuracy']:.4f} ({acc_pct:.2f}%) |",
        f"| **Balanced Accuracy** | "
        f"{metrics.get('balanced_accuracy', 0.0):.4f} |",
        f"| **Precision (TB)** | {metrics['precision']:.4f} |",
        f"| **Recall / Sensitivity (TB)** | {metrics['recall']:.4f} |",
        f"| **Specificity (Normal)** | {specificity:.4f} |",
        f"| **F1-Score** | {metrics['f1']:.4f} |",
        f"| **MCC** | {metrics.get('mcc', 0.0):.4f} |",
        f"| **ROC-AUC** | {metrics['roc_auc']:.4f} |",
        f"| **PR-AUC** | {metrics.get('pr_auc', 0.0):.4f} |",
        "",
        "## Confusion Matrix",
        "",
        "| | Predicted Normal | Predicted TB | Total True |",
        "|---|---|---|---|",
        f"| **True Normal** | {tn} (TN) | {fp} (FP) | {tn + fp} |",
        f"| **True TB** | {fn} (FN) | {tp} (TP) | {fn + tp} |",
        (
            f"| **Total Predicted** | {tn + fn} | {fp + tp} | "
            f"{metrics['sample_count']} |"
        ),
        "",
        "## Classification Breakdown",
        "",
        "```text",
        f"{report_text}",
        "```",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    LOGGER.info("Saved evaluation report to %s", md_path)
    return md_path
