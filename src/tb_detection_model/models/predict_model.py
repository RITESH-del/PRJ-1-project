"""Inference, evaluation, and reporting for DINOv2 TB models."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModelForImageClassification

from tb_detection_model.data.make_dataset import (
    compute_high_pass_residual,
    generate_lung_mask,
    normalize_xray,
)
from tb_detection_model.models.tta import (
    TTAConfig,
    predict_batch_with_tta,
)

LOGGER = logging.getLogger(__name__)

LABEL_TO_ID = {"Normal": 0, "TB": 1}
ID_TO_LABEL = {0: "Normal", 1: "TB"}


def find_clinical_operating_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    method: str = "youden",
    target_sensitivity: float = 0.90,
) -> float:
    """Find clinical operating decision threshold from ROC curve.

    Methods:
    - 'youden': Maximizes Youden's J-statistic (Sensitivity + Specificity - 1).
    - 'triage' / 'who_tpp': Maximizes threshold where
      Sensitivity >= target_sensitivity (default 0.90).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    if method == "youden":
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        return float(thresholds[best_idx])
    elif method in ("triage", "who_tpp"):
        idxs = np.where(tpr >= target_sensitivity)[0]
        if len(idxs) > 0:
            return float(thresholds[idxs[0]])
        return 0.5
    return 0.5


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute classification metrics from predictions and probabilities."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except (ValueError, IndexError):
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred).tolist()
    tn = cm[0][0] if len(cm) > 0 and len(cm[0]) > 0 else 0
    fp = cm[0][1] if len(cm) > 0 and len(cm[0]) > 1 else 0
    fn = cm[1][0] if len(cm) > 1 and len(cm[1]) > 0 else 0
    tp = cm[1][1] if len(cm) > 1 and len(cm[1]) > 1 else 0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    clf_rep = classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "TB"],
        output_dict=True,
        zero_division=0,
    )

    clinical_points: dict[str, Any] = {}
    try:
        tau_youden = find_clinical_operating_threshold(
            y_true, y_prob, method="youden"
        )
        pred_youden = (y_prob >= tau_youden).astype(int)
        cm_y = confusion_matrix(y_true, pred_youden)
        tn_y = cm_y[0][0] if len(cm_y) > 0 and len(cm_y[0]) > 0 else 0
        fp_y = cm_y[0][1] if len(cm_y) > 0 and len(cm_y[0]) > 1 else 0
        clinical_points["youden"] = {
            "threshold": tau_youden,
            "accuracy": float(accuracy_score(y_true, pred_youden)),
            "sensitivity": float(
                recall_score(y_true, pred_youden, zero_division=0)
            ),
            "specificity": (
                float(tn_y / (tn_y + fp_y)) if (tn_y + fp_y) > 0 else 0.0
            ),
            "f1": float(f1_score(y_true, pred_youden, zero_division=0)),
        }

        tau_triage = find_clinical_operating_threshold(
            y_true, y_prob, method="triage", target_sensitivity=0.90
        )
        pred_triage = (y_prob >= tau_triage).astype(int)
        cm_t = confusion_matrix(y_true, pred_triage)
        tn_t = cm_t[0][0] if len(cm_t) > 0 and len(cm_t[0]) > 0 else 0
        fp_t = cm_t[0][1] if len(cm_t) > 0 and len(cm_t[0]) > 1 else 0
        clinical_points["who_tpp_triage"] = {
            "threshold": tau_triage,
            "accuracy": float(accuracy_score(y_true, pred_triage)),
            "sensitivity": float(
                recall_score(y_true, pred_triage, zero_division=0)
            ),
            "specificity": (
                float(tn_t / (tn_t + fp_t)) if (tn_t + fp_t) > 0 else 0.0
            ),
            "f1": float(f1_score(y_true, pred_triage, zero_division=0)),
        }
    except Exception:
        pass

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "classification_report": clf_rep,
        "sample_count": int(len(y_true)),
        "clinical_operating_points": clinical_points,
    }


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
    tta_config: TTAConfig | None = None,
    tta_scales: tuple[int, ...] = (480, 518, 560),
    tta_hflip: bool = True,
    tta_multi_crop: bool = False,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on dataloader and compute performance metrics."""
    model.eval()
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs: list[float] = []

    cfg: TTAConfig | None = None
    if use_tta:
        cfg = tta_config or TTAConfig(
            scales=tta_scales,
            hflip=tta_hflip,
            multi_crop=tta_multi_crop,
        )

    with torch.no_grad():
        for images, labels, _ in dataloader:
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
            preds = torch.argmax(probs, dim=1).cpu().numpy()

            all_targets.extend(labels.numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(tb_probs.tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    metrics = compute_metrics(y_true, y_pred, y_prob)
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
    return metrics, y_true, y_pred, y_prob


def _inspect_directory_config(path: Path) -> tuple[str, str]:
    """Extract model_type and model_name from config.json if present."""
    config_file = path / "config.json"
    if not config_file.exists():
        return "", ""
    try:
        with open(config_file, encoding="utf-8") as f:
            cfg = json.load(f)
        return str(cfg.get("model_type", "")), str(
            cfg.get("model_name", "")
        )
    except Exception:
        return "", ""


def _load_from_directory(
    path: Path,
    model_name: str,
    device: torch.device,
) -> nn.Module:
    """Load model from saved directory."""
    from tb_detection_model.models.train_model import (
        build_model,
        is_densenet_model,
        is_timm_model,
    )

    model_type, cfg_name = _inspect_directory_config(path)
    target_name = cfg_name or model_name

    for ckpt_name in ("best_model.pt", "final_model.pt", "model.pt"):
        candidate = path / ckpt_name
        if candidate.is_file():
            return _load_from_file(candidate, target_name, device)

    if is_densenet_model(target_name) or model_type == "densenet121":
        return build_model("densenet121", num_labels=2, pretrained=False)

    if is_timm_model(target_name) or model_type == "timm":
        return build_model(target_name, num_labels=2, pretrained=False)

    return AutoModelForImageClassification.from_pretrained(
        path,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )


def _load_from_file(
    path: Path,
    model_name: str,
    device: torch.device,
) -> nn.Module:
    """Load model from checkpoint file."""
    from tb_detection_model.models.train_model import build_model

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    target_name = model_name
    if isinstance(checkpoint, dict) and "model_name" in checkpoint:
        target_name = str(checkpoint["model_name"])
    else:
        model_type, cfg_name = _inspect_directory_config(path.parent)
        if cfg_name:
            target_name = cfg_name

    model = build_model(target_name, num_labels=2, pretrained=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    return model


def is_hf_identifier(identifier: str) -> bool:
    """Check whether a string matches a Hugging Face repo identifier."""
    cleaned = identifier.strip()
    if cleaned.startswith("hf:"):
        return True
    if "/" in cleaned and not Path(cleaned).exists():
        return True
    return False


def load_from_huggingface(
    repo_id: str,
    device: torch.device | None = None,
    num_labels: int = 2,
    token: str | None = None,
    revision: str | None = None,
) -> nn.Module:
    """Load an image classification model directly from Hugging Face Hub."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clean_repo = repo_id.removeprefix("hf:").strip()
    auth_token = token or os.environ.get("HF_TOKEN")
    transformers.logging.set_verbosity_error()

    try:
        model = AutoModelForImageClassification.from_pretrained(
            clean_repo,
            num_labels=num_labels,
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
            ignore_mismatched_sizes=True,
            token=auth_token,
            revision=revision,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model from Hugging Face repository "
            f"'{clean_repo}': {exc}"
        ) from exc

    model.to(device)
    model.eval()
    return model


def pull_model_from_huggingface(
    repo_id: str,
    output_dir: Path | str,
    token: str | None = None,
    revision: str | None = None,
) -> Path:
    """Download and save a model from Hugging Face Hub to a directory."""
    clean_repo = repo_id.removeprefix("hf:").strip()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    auth_token = token or os.environ.get("HF_TOKEN")

    model = AutoModelForImageClassification.from_pretrained(
        clean_repo,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
        token=auth_token,
        revision=revision,
    )
    model.save_pretrained(out_path)

    try:
        from transformers import AutoImageProcessor

        processor = AutoImageProcessor.from_pretrained(
            clean_repo,
            token=auth_token,
            revision=revision,
        )
        processor.save_pretrained(out_path)
    except Exception:
        pass

    return out_path


def load_trained_model(
    model_path_or_dir: Path | str | None = None,
    model_name: str = "facebook/dinov2-small",
    device: torch.device | None = None,
    hf_model: str | None = None,
    hf_token: str | None = None,
    revision: str | None = None,
) -> nn.Module:
    """Load model weights from checkpoint, directory, or Hugging Face."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transformers.logging.set_verbosity_error()

    if hf_model:
        return load_from_huggingface(
            hf_model,
            device=device,
            token=hf_token,
            revision=revision,
        )

    if model_path_or_dir is None:
        from tb_detection_model.models.train_model import (
            build_model,
            is_timm_model,
        )

        if is_timm_model(model_name):
            model = build_model(model_name, num_labels=2, pretrained=True)
            model.to(device)
            model.eval()
            return model
        raise ValueError("Either model_path or hf_model must be specified.")

    path_str = str(model_path_or_dir)
    if is_hf_identifier(path_str):
        return load_from_huggingface(
            path_str,
            device=device,
            token=hf_token,
            revision=revision,
        )

    path = Path(model_path_or_dir)
    if path.is_dir():
        model = _load_from_directory(path, model_name, device)
    elif path.is_file():
        model = _load_from_file(path, model_name, device)
    else:
        from tb_detection_model.models.train_model import (
            build_model,
            is_timm_model,
        )

        if is_timm_model(path_str):
            model = build_model(path_str, num_labels=2, pretrained=True)
        else:
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
    model.to(device)
    model.eval()
    return model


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
        image = cv2.resize(
            image, (518, 518), interpolation=cv2.INTER_AREA
        )

    if dual_representation:
        ch0 = normalize_xray(image)
        mask = generate_lung_mask(image)
        lung_isolated = cv2.bitwise_and(image, image, mask=mask)
        ch1 = normalize_xray(lung_isolated)
        ch1[mask == 0] = 0.0
        edge_map = compute_high_pass_residual(image)
        ch2 = normalize_xray(edge_map)
        tensor = (
            torch.from_numpy(np.stack([ch0, ch1, ch2], axis=0))
            .unsqueeze(0)
            .float()
            .to(device)
        )
    else:
        normalized = normalize_xray(image)
        tensor = (
            torch.from_numpy(normalized)
            .unsqueeze(0)
            .repeat(3, 1, 1)
            .unsqueeze(0)
            .float()
            .to(device)
        )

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
            probs = (
                torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            )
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
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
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
        else "dinov2"
        if "dino" in model_name.lower()
        else model_name.split("/")[-1].replace("-", "_")
    )
    display_title = (
        "DenseNet121"
        if "densenet" in model_name.lower()
        else "DINOv2"
        if "dino" in model_name.lower()
        else model_name
    )

    # Save metrics JSON (both model-specific and split default)
    json_path = report_path / f"metrics_{model_slug}_{split_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(
        report_path / f"metrics_{split_name}.json", "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    # Generate figures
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

    # Generate markdown report
    md_path = report_path / f"{model_slug}_evaluation_report_{split_name}.md"
    cm = metrics["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    header = (
        f"# {display_title} Tuberculosis Detection - "
        f"{split_name.capitalize()} Evaluation Report"
    )
    acc_pct = metrics['accuracy'] * 100
    report_text = classification_report(
        y_true,
        (y_prob >= 0.5).astype(int),
        target_names=["Normal", "TB"],
        zero_division=0,
    )

    lines = [
        header,
        "",
        f"- **Model Architecture**: `{model_name}`",
        f"- **Evaluation Split**: `{split_name}`",
        f"- **Total Samples**: {metrics['sample_count']}",
    ]
    tta_meta = metrics.get("tta")
    if tta_meta and tta_meta.get("enabled"):
        scales_str = ", ".join(str(s) for s in tta_meta.get("scales", []))
        lines.append(
            f"- **Test-Time Augmentation (TTA)**: Enabled "
            f"({tta_meta.get('num_views')} views: scales=[{scales_str}], "
            f"hflip={tta_meta.get('hflip')}, "
            f"multi_crop={tta_meta.get('multi_crop')})"
        )
    lines.extend(
        [
            "",
            "## Summary Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| **Accuracy** | {metrics['accuracy']:.4f} ({acc_pct:.2f}%) |",
            f"| **Precision (TB)** | {metrics['precision']:.4f} |",
            f"| **Recall / Sensitivity (TB)** | {metrics['recall']:.4f} |",
            f"| **Specificity (Normal)** | {specificity:.4f} |",
            f"| **F1-Score** | {metrics['f1']:.4f} |",
            f"| **ROC-AUC** | {metrics['roc_auc']:.4f} |",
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
            "## Visualizations",
            "",
            f"- Confusion Matrix: `figures/{cm_fig_path.name}`",
            f"- ROC Curve: `figures/{roc_fig_path.name}`",
        ]
    )
    if history and history.get("train_loss"):
        lines.append(f"- Training Curves: `figures/{history_fig_path.name}`")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    LOGGER.info("Saved evaluation report to %s", md_path)
    return md_path
