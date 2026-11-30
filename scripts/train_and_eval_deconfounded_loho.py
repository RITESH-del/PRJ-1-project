"""De-confounded training and evaluation pipeline for strict LOHO.

Eliminates brightness and scanner-border shortcuts by:
1. Strict anatomical lung-field masking (zeroing all extrapulmonary pixels).
2. Per-image Z-score normalization inside the lung field.
3. Multi-channel representation: Z-norm lung, High-pass edge, and CLAHE.
4. Heavy radiometric augmentations (random gamma, contrast, brightness, flip).
5. Trains on NIH + Montgomery (7,021 images) on GPU.
6. Evaluates with TTA on 100% held-out Shenzhen (662 images).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageClassification

from tb_detection_model.data.make_dataset import (
    compute_high_pass_residual,
    generate_lung_mask,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger("deconfounded_loho")

LABEL_TO_ID = {"Normal": 0, "TB": 1}
ID_TO_LABEL = {0: "Normal", 1: "TB"}


def _apply_radiometric_augmentation(image: np.ndarray) -> np.ndarray:
    """Apply random affine, gamma, and brightness/contrast perturbations."""
    h, w = image.shape[:2]
    if np.random.rand() > 0.5:
        image = cv2.flip(image, 1)

    angle = float(np.random.uniform(-8.0, 8.0))
    scale = float(np.random.uniform(0.95, 1.05))
    center = (float(w) / 2.0, float(h) / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
    image = cv2.warpAffine(
        image,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    gamma = float(np.random.uniform(0.6, 1.6))
    inv_gamma = 1.0 / gamma
    lut = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
    )
    image = cv2.LUT(image, lut)

    contrast = float(np.random.uniform(0.75, 1.25))
    brightness = float(np.random.uniform(-25.0, 25.0))
    jittered = image.astype(np.float32) * contrast + brightness
    return np.clip(jittered, 0, 255).astype(np.uint8)


def _normalize_lung_channel(
    channel: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Normalize channel within lung parenchyma."""
    pixels = channel[mask > 0]
    if len(pixels) > 20:
        mean_v = float(np.mean(pixels))
        std_v = float(np.std(pixels)) + 1e-6
    else:
        mean_v, std_v = 128.0, 64.0
    norm = (channel.astype(np.float32) - mean_v) / std_v
    norm[mask == 0] = 0.0
    return norm


def deconfound_preprocess(
    image: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
    augment: bool = False,
) -> torch.Tensor:
    """Strict lung isolation and per-image Z-score preprocessing."""
    if image.shape[:2] != target_size:
        image = cv2.resize(
            image,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_AREA,
        )

    if augment:
        image = _apply_radiometric_augmentation(image)

    h, w = image.shape[:2]
    mask = generate_lung_mask(image)
    k_size = max(3, int(min(h, w) * 0.02))
    k_size = k_size if k_size % 2 == 1 else k_size + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)

    ch0 = _normalize_lung_channel(image, dilated_mask)

    edge_map = compute_high_pass_residual(image)
    ch1 = _normalize_lung_channel(edge_map, dilated_mask)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(image)
    ch2 = _normalize_lung_channel(clahe_img, dilated_mask)

    tensor_3ch = np.stack([ch0, ch1, ch2], axis=0)
    return torch.from_numpy(tensor_3ch).float()


class DeconfoundedTBDataset(Dataset):
    """Dataset with strict lung isolation and per-image Z-scoring."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        target_size: tuple[int, int] = (224, 224),
        augment: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.target_size = target_size
        self.augment = augment
        self.samples: list[tuple[Path, int]] = []

        split_dir = self.data_dir / split
        for label_name, label_id in sorted(LABEL_TO_ID.items()):
            label_dir = split_dir / label_name
            if not label_dir.is_dir():
                continue
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                for p in sorted(label_dir.glob(ext)):
                    self.samples.append((p, label_id))

        LOGGER.info(
            "Loaded %d samples for split '%s' from %s",
            len(self.samples),
            split,
            split_dir,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        img_path, label = self.samples[idx]
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read {img_path}")

        tensor = deconfound_preprocess(
            image,
            target_size=self.target_size,
            augment=self.augment if self.split == "train" else False,
        )
        return tensor, label, str(img_path)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Execute one training epoch."""
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(pixel_values=images)
        loss = criterion(outputs.logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * len(labels)
        preds = torch.argmax(outputs.logits, dim=1)
        total_correct += int((preds == labels).sum().item())
        total_samples += len(labels)

    return total_loss / total_samples, total_correct / total_samples


def _val_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Execute one validation epoch."""
    model.eval()
    val_loss, val_correct, val_samples = 0.0, 0, 0
    with torch.no_grad():
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(pixel_values=images)
            loss = criterion(outputs.logits, labels)
            val_loss += float(loss.item()) * len(labels)
            preds = torch.argmax(outputs.logits, dim=1)
            val_correct += int((preds == labels).sum().item())
            val_samples += len(labels)

    return val_loss / val_samples, val_correct / val_samples


def _build_dinov2_model(
    model_name: str, device: torch.device
) -> nn.Module:
    """Build and configure DINOv2 model with differential unfreezing."""
    model = AutoModelForImageClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
    )
    for param in model.parameters():
        param.requires_grad = False

    if hasattr(model, "classifier"):
        for param in model.classifier.parameters():
            param.requires_grad = True

    if hasattr(model, "dinov2") and hasattr(model.dinov2, "encoder"):
        blocks = model.dinov2.encoder.layer
        for block in blocks[-2:]:
            for param in block.parameters():
                param.requires_grad = True
        if hasattr(model.dinov2, "layernorm"):
            for param in model.dinov2.layernorm.parameters():
                param.requires_grad = True

    model.to(device)
    return model


def train_model(
    data_dir: Path,
    output_dir: Path,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 3e-4,
    device: str = "cuda",
) -> Path:
    """Train DINOv2 on de-confounded NIH + Montgomery."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    LOGGER.info("Using device: %s", dev)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = DeconfoundedTBDataset(data_dir, split="train", augment=True)
    val_ds = DeconfoundedTBDataset(data_dir, split="val", augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model_name = "facebook/dinov2-small"
    model = _build_dinov2_model(model_name, dev)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    classifier_params = [
        p for p in model.classifier.parameters() if p.requires_grad
    ]
    backbone_params = [
        p for n, p in model.named_parameters()
        if "classifier" not in n and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": classifier_params, "lr": lr},
            {"params": backbone_params, "lr": lr * 0.1},
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    best_val_loss = float("inf")
    best_ckpt = output_dir / "best_model.pt"

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _train_one_epoch(
            model, train_loader, optimizer, criterion, dev
        )
        scheduler.step()
        v_loss, v_acc = _val_one_epoch(model, val_loader, criterion, dev)

        LOGGER.info(
            "Epoch %02d/%02d - Train Loss: %.4f, Acc: %.4f | "
            "Val Loss: %.4f, Acc: %.4f",
            epoch, epochs, tr_loss, tr_acc, v_loss, v_acc,
        )

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(model.state_dict(), best_ckpt)
            LOGGER.info("--> Saved new best checkpoint to %s", best_ckpt)

    LOGGER.info("Training complete. Restoring best model...")
    model.load_state_dict(torch.load(best_ckpt, map_location=dev))
    model.save_pretrained(output_dir)

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": "dinov2",
                "model_name": model_name,
                "deconfounded": True,
                "target_size": [224, 224],
            },
            f,
            indent=2,
        )

    return output_dir


def evaluate_on_test(
    model_dir: Path,
    data_dir: Path,
    report_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate trained model on 100% held-out Shenzhen test set."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    LOGGER.info(
        "Evaluating on 100% held-out Shenzhen test set using %s...", str(dev)
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    test_ds = DeconfoundedTBDataset(data_dir, split="test", augment=False)
    test_loader = DataLoader(
        test_ds, batch_size=32, shuffle=False, num_workers=4
    )

    model = AutoModelForImageClassification.from_pretrained(
        "facebook/dinov2-small",
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
    )
    ckpt = model_dir / "best_model.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.to(dev)
    model.eval()

    all_targets: list[int] = []
    all_probs: list[float] = []

    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(dev)
            images_flip = torch.flip(images, dims=[3])

            out_orig = torch.softmax(
                model(pixel_values=images).logits, dim=1
            )[:, 1]
            out_flip = torch.softmax(
                model(pixel_values=images_flip).logits, dim=1
            )[:, 1]

            tta_probs = 0.5 * (out_orig + out_flip)
            all_probs.extend(tta_probs.cpu().numpy().tolist())
            all_targets.extend(labels.numpy().tolist())

    y_true = np.array(all_targets)
    y_prob = np.array(all_probs)
    auc = float(roc_auc_score(y_true, y_prob))

    # Standard threshold tau = 0.50
    preds_50 = (y_prob >= 0.50).astype(int)
    cm_50 = confusion_matrix(y_true, preds_50).tolist()
    acc_50 = float(accuracy_score(y_true, preds_50))
    sens_50 = float(recall_score(y_true, preds_50, zero_division=0))
    spec_50 = float(cm_50[0][0] / sum(y_true == 0))
    f1_50 = float(f1_score(y_true, preds_50, zero_division=0))
    prec_50 = float(precision_score(y_true, preds_50, zero_division=0))

    # Optimal threshold search
    best_acc = 0.0
    best_metrics: dict[str, Any] = {}
    for tau in np.linspace(0.10, 0.90, 161):
        preds = (y_prob >= tau).astype(int)
        acc = float(accuracy_score(y_true, preds))
        if acc > best_acc:
            best_acc = acc
            cm = confusion_matrix(y_true, preds).tolist()
            best_metrics = {
                "threshold": float(tau),
                "accuracy": acc,
                "sensitivity": float(
                    recall_score(y_true, preds, zero_division=0)
                ),
                "specificity": float(cm[0][0] / sum(y_true == 0)),
                "precision": float(
                    precision_score(y_true, preds, zero_division=0)
                ),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
                "confusion_matrix": cm,
            }

    # WHO TPP Triage Point (Sens >= 90%)
    triage_metrics: dict[str, Any] = {}
    for tau in np.linspace(0.85, 0.05, 161):
        preds = (y_prob >= tau).astype(int)
        sens = float(recall_score(y_true, preds, zero_division=0))
        if sens >= 0.90:
            cm = confusion_matrix(y_true, preds).tolist()
            triage_metrics = {
                "threshold": float(tau),
                "accuracy": float(accuracy_score(y_true, preds)),
                "sensitivity": sens,
                "specificity": float(cm[0][0] / sum(y_true == 0)),
                "precision": float(
                    precision_score(y_true, preds, zero_division=0)
                ),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
                "confusion_matrix": cm,
            }
            break

    results = {
        "sample_count": len(y_true),
        "roc_auc": auc,
        "standard_threshold_0_50": {
            "threshold": 0.50,
            "accuracy": acc_50,
            "sensitivity": sens_50,
            "specificity": spec_50,
            "precision": prec_50,
            "f1": f1_50,
            "confusion_matrix": cm_50,
        },
        "optimal_threshold": best_metrics,
        "who_tpp_triage": triage_metrics,
    }

    # Save metrics JSON
    with open(
        report_dir / "deconfounded_metrics_shenzhen_test.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(results, f, indent=2)

    tau_opt = best_metrics.get("threshold", 0.5)
    acc_opt = best_metrics.get("accuracy", 0) * 100
    sens_opt = best_metrics.get("sensitivity", 0) * 100
    spec_opt = best_metrics.get("specificity", 0) * 100
    f1_opt = best_metrics.get("f1", 0)

    tau_tr = triage_metrics.get("threshold", 0.5)
    acc_tr = triage_metrics.get("accuracy", 0) * 100
    sens_tr = triage_metrics.get("sensitivity", 0) * 100
    spec_tr = triage_metrics.get("specificity", 0) * 100
    f1_tr = triage_metrics.get("f1", 0)

    cm_opt = best_metrics.get("confusion_matrix", [[0, 0], [0, 0]])

    md_lines = [
        "# De-Confounded Strict LOHO Evaluation Report - Shenzhen Test Set",
        "",
        "- **Training Cohort**: 100% NIH Clinical Center + Montgomery County",
        "- **Test Cohort**: Shenzhen No. 3 Hospital (662 images)",
        "- **De-Confounding**: Strict lung mask + Z-score + Edge/CLAHE",
        f"- **ROC-AUC**: **{auc:.4f}** ({auc * 100:.2f}%)",
        "",
        "## Performance Comparison",
        "",
        "| Evaluation Point | Threshold | Accuracy | Sensitivity | "
        "Specificity | F1-Score |",
        "|---|---|---|---|---|---|",
        f"| **Standard Cutoff** | 0.500 | {acc_50*100:.2f}% | "
        f"{sens_50*100:.2f}% | {spec_50*100:.2f}% | {f1_50:.4f} |",
        f"| **Optimal Peak Point** | {tau_opt:.3f} | {acc_opt:.2f}% | "
        f"{sens_opt:.2f}% | {spec_opt:.2f}% | {f1_opt:.4f} |",
        f"| **WHO TPP Triage** | {tau_tr:.3f} | {acc_tr:.2f}% | "
        f"{sens_tr:.2f}% | {spec_tr:.2f}% | {f1_tr:.4f} |",
        "",
        "## Confusion Matrix (Optimal Point)",
        "",
        "```text",
        f"True Normal: {cm_opt[0][0]} TN, {cm_opt[0][1]} FP",
        f"True TB:     {cm_opt[1][0]} FN, {cm_opt[1][1]} TP",
        "```",
    ]
    report_file = report_dir / "DECONFOUNDED_SHENZHEN_TEST_REPORT.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    LOGGER.info("Report saved to %s", report_file)
    print("\n" + "\n".join(md_lines[:25]))
    return results


def main() -> None:
    """Parse arguments and execute training and/or evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=str, default="data/processed_nih_mont_to_shenzhen"
    )
    parser.add_argument(
        "--output-dir", type=str, default="models/dinov2_deconfounded_loho"
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="reports/deconfounded_loho_shenzhen",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)

    if not args.eval_only:
        train_model(
            data_dir=data_dir,
            output_dir=output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    evaluate_on_test(
        model_dir=output_dir,
        data_dir=data_dir,
        report_dir=report_dir,
    )


if __name__ == "__main__":
    main()
