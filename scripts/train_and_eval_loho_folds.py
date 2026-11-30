"""3-Fold Leave-One-Hospital-Out (LOHO) Training & Evaluation.

Implements strict hospital isolation, foundation Vision Transformer (DINOv2)
adaptation with differential learning rates, apical-preserved lung
segmentation, balanced cross-site sampling, validation-locked thresholding,
and clinical biostatistics with DeLong and Wilson 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModelForImageClassification

from tb_detection_model.data.lung_segmentation import segment_lung_fields
from tb_detection_model.models.biostatistics import ClinicalThresholdLock

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger("loho_folds")

LABEL_TO_ID = {"Normal": 0, "TB": 1}
ID_TO_LABEL = {0: "Normal", 1: "TB"}


class FocalLoss(nn.Module):
    """Focal Loss with alpha class-weighting and gamma focusing parameter."""

    def __init__(
        self,
        alpha: float = 0.65,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        fl = alpha_t * ((1.0 - pt) ** self.gamma) * ce
        if self.reduction == "mean":
            return fl.mean()
        if self.reduction == "sum":
            return fl.sum()
        return fl


def _apply_augmentation(image: np.ndarray) -> np.ndarray:
    """Fast on-the-fly radiometric and spatial data augmentation."""
    h, w = image.shape[:2]
    if np.random.rand() > 0.5:
        image = cv2.flip(image, 1)

    angle = float(np.random.uniform(-7.0, 7.0))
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

    gamma = float(np.random.uniform(0.80, 1.25))
    inv_gamma = 1.0 / gamma
    lut = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
    )
    image = cv2.LUT(image, lut)

    contrast = float(np.random.uniform(0.85, 1.15))
    brightness = float(np.random.uniform(-15.0, 15.0))
    jittered = image.astype(np.float32) * contrast + brightness
    return np.clip(jittered, 0, 255).astype(np.uint8)


class LOHOFoldDataset(Dataset):
    """In-memory dataset for LOHO cross-validation with apical preservation."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        target_size: tuple[int, int] = (518, 518),
        is_train: bool = False,
        segment_lungs: bool = True,
    ) -> None:
        self.samples = samples
        self.target_size = target_size
        self.is_train = is_train
        self.segment_lungs = segment_lungs
        self.preloaded_images: list[np.ndarray] = []

        LOGGER.info(
            "Preloading %d images into RAM (size=%s, train=%s)...",
            len(samples),
            target_size,
            is_train,
        )
        t0 = time.time()
        for s in samples:
            img = cv2.imread(str(s["path"]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.full(target_size, 128, dtype=np.uint8)
            elif img.shape != target_size:
                img = cv2.resize(
                    img, target_size, interpolation=cv2.INTER_AREA
                )

            if self.segment_lungs:
                res = segment_lung_fields(
                    img,
                    preserve_apices=True,
                    remove_artifacts=True,
                    target_size=target_size,
                )
                img = res.segmented_image

            self.preloaded_images.append(img)
        dt = time.time() - t0
        LOGGER.info(
            "Preloaded %d images in %.2fs (%.2f ms/image)",
            len(samples),
            dt,
            (dt / len(samples) * 1000) if samples else 0.0,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        img = self.preloaded_images[idx]
        if self.is_train:
            img = _apply_augmentation(img)

        # Standardize inside lung field: mean=127.5, std=63.75
        img_norm = (img.astype(np.float32) - 127.5) / 63.75
        tensor = (
            torch.from_numpy(img_norm).unsqueeze(0).repeat(3, 1, 1).float()
        )
        label = self.samples[idx]["label"]
        filename = self.samples[idx]["filename"]
        return tensor, label, filename


def _gather_hospital_samples(
    hospital_dir: Path,
    splits: list[str],
    hospital_name: str,
) -> list[dict[str, Any]]:
    """Gather sample metadata from hospital splits."""
    samples = []
    for sp in splits:
        sp_dir = hospital_dir / sp
        if not sp_dir.exists():
            continue
        for label_name, label_id in sorted(LABEL_TO_ID.items()):
            label_dir = sp_dir / label_name
            if not label_dir.is_dir():
                continue
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                for p in sorted(label_dir.glob(ext)):
                    samples.append(
                        {
                            "path": p,
                            "filename": f"{sp}/{label_name}/{p.name}",
                            "label": label_id,
                            "hospital": hospital_name,
                            "split": sp,
                        }
                    )
    return samples


def get_loho_fold_datasets(
    fold_id: str,
    base_dir: str = "data/processed_hospitals",
    target_size: tuple[int, int] = (518, 518),
    segment_lungs: bool = True,
) -> tuple[
    LOHOFoldDataset, LOHOFoldDataset, LOHOFoldDataset, str, list[float]
]:
    """Construct deterministic train, val, and test datasets for LOHO fold."""
    base = Path(base_dir)
    nih_dir = base / "nih"
    sh_dir = base / "shenzhen"
    mo_dir = base / "montgomery"

    if fold_id == "fold_2":
        # Target: Shenzhen OOD
        target_name = "shenzhen"
        train_samples = _gather_hospital_samples(
            nih_dir, ["train"], "nih"
        ) + _gather_hospital_samples(mo_dir, ["train"], "montgomery")
        val_samples = _gather_hospital_samples(
            nih_dir, ["val"], "nih"
        ) + _gather_hospital_samples(mo_dir, ["val"], "montgomery")
        test_samples = _gather_hospital_samples(
            sh_dir, ["train", "val", "test"], "shenzhen"
        )

        sample_weights = []
        for s in train_samples:
            w = 8.0 if s["hospital"] == "montgomery" else 1.0
            sample_weights.append(w)

    elif fold_id == "fold_1":
        # Target: NIH OOD
        target_name = "nih"
        train_samples = _gather_hospital_samples(
            sh_dir, ["train"], "shenzhen"
        ) + _gather_hospital_samples(mo_dir, ["train"], "montgomery")
        val_samples = _gather_hospital_samples(
            sh_dir, ["val"], "shenzhen"
        ) + _gather_hospital_samples(mo_dir, ["val"], "montgomery")
        test_samples = _gather_hospital_samples(
            nih_dir, ["train", "val", "test"], "nih"
        )

        sample_weights = []
        for s in train_samples:
            w = 4.0 if s["hospital"] == "montgomery" else 1.0
            sample_weights.append(w)

    elif fold_id == "fold_3":
        # Target: Montgomery OOD
        target_name = "montgomery"
        train_samples = _gather_hospital_samples(
            nih_dir, ["train"], "nih"
        ) + _gather_hospital_samples(sh_dir, ["train"], "shenzhen")
        val_samples = _gather_hospital_samples(
            nih_dir, ["val"], "nih"
        ) + _gather_hospital_samples(sh_dir, ["val"], "shenzhen")
        test_samples = _gather_hospital_samples(
            mo_dir, ["train", "val", "test"], "montgomery"
        )

        sample_weights = []
        for s in train_samples:
            w = 10.0 if s["hospital"] == "shenzhen" else 1.0
            sample_weights.append(w)

    else:
        raise ValueError(f"Unknown fold_id: {fold_id}")

    train_ds = LOHOFoldDataset(
        train_samples,
        target_size=target_size,
        is_train=True,
        segment_lungs=segment_lungs,
    )
    val_ds = LOHOFoldDataset(
        val_samples,
        target_size=target_size,
        is_train=False,
        segment_lungs=segment_lungs,
    )
    test_ds = LOHOFoldDataset(
        test_samples,
        target_size=target_size,
        is_train=False,
        segment_lungs=segment_lungs,
    )

    LOGGER.info(
        "LOHO %s (Target: %s): Train=%d, Val=%d, Test=%d (Zero Leakage)",
        fold_id,
        target_name,
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )
    return train_ds, val_ds, test_ds, target_name, sample_weights


def build_dinov2_model(
    model_name: str = "facebook/dinov2-base",
    train_top_k: int = 4,
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    """Build DINOv2 model with differential top-k layer unfreezing."""
    LOGGER.info("Loading %s...", model_name)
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
        layers = model.dinov2.encoder.layer
        num_layers = len(layers)
        unfreeze_start = max(0, num_layers - train_top_k)
        LOGGER.info(
            "Unfreezing layers %d to %d (top %d blocks)",
            unfreeze_start,
            num_layers - 1,
            train_top_k,
        )
        for i in range(unfreeze_start, num_layers):
            for param in layers[i].parameters():
                param.requires_grad = True

        if hasattr(model.dinov2, "layernorm"):
            for param in model.dinov2.layernorm.parameters():
                param.requires_grad = True

    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    LOGGER.info(
        "Model ready: %d / %d parameters trainable (%.2f%%)",
        trainable,
        total,
        trainable / total * 100,
    )
    return model


def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Evaluate dataset split, returning (y_true, y_prob, filenames)."""
    model.eval()
    all_targets = []
    all_probs = []
    all_files = []

    with torch.no_grad():
        for images, labels, files in loader:
            images = images.to(device)
            outputs = model(pixel_values=images)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1]

            if use_tta:
                images_flip = torch.flip(images, dims=[3])
                outputs_flip = model(pixel_values=images_flip)
                probs_flip = torch.softmax(outputs_flip.logits, dim=1)[:, 1]
                probs = 0.5 * (probs + probs_flip)

            all_targets.append(labels.numpy())
            all_probs.append(probs.cpu().numpy())
            all_files.extend(files)

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    return y_true, y_prob, all_files


def train_loho_fold(
    fold_id: str,
    model_name: str = "facebook/dinov2-base",
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 5e-4,
    backbone_lr: float = 3e-5,
    train_top_k: int = 4,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_base: str = "models/loho_folds",
    report_base: str = "reports/loho_folds",
    segment_lungs: bool = True,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Train and evaluate a complete LOHO fold."""
    device = torch.device(device_str)
    LOGGER.info("Starting training for %s on device: %s", fold_id, device)

    train_ds, val_ds, test_ds, target_name, sample_weights = (
        get_loho_fold_datasets(
            fold_id=fold_id,
            target_size=(518, 518),
            segment_lungs=segment_lungs,
        )
    )

    sampler = (
        WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_ds),
            replacement=True,
        )
        if sample_weights
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_dinov2_model(
        model_name=model_name,
        train_top_k=train_top_k,
        device=device,
    )

    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=1e-4,
    )
    criterion = FocalLoss(alpha=0.65, gamma=2.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_auc = -1.0
    best_weights_path = Path(output_base) / fold_id / "best_model.pt"
    best_weights_path.parent.mkdir(parents=True, exist_ok=True)

    if not (eval_only and best_weights_path.exists()):
        LOGGER.info("--- Beginning %d Epochs of Training ---", epochs)
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            total_samples = 0

            for images, labels, _ in train_loader:
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.amp.autocast(
                    "cuda", enabled=(device.type == "cuda")
                ):
                    outputs = model(pixel_values=images)
                    loss = criterion(outputs.logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += float(loss.item()) * len(labels)
                total_samples += len(labels)

            train_loss = running_loss / total_samples
            y_val_true, y_val_prob, _ = evaluate_split(
                model, val_loader, device, use_tta=False
            )
            val_auc = float(roc_auc_score(y_val_true, y_val_prob))
            elapsed = time.time() - t0

            LOGGER.info(
                "Epoch %d/%d (%.1fs) | Train Loss: %.4f | Val AUC: %.4f",
                epoch,
                epochs,
                elapsed,
                train_loss,
                val_auc,
            )

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_auc": val_auc,
                        "model_name": model_name,
                    },
                    best_weights_path,
                )
                LOGGER.info(
                    "-> Saved best checkpoint (Val AUC: %.4f) to %s",
                    val_auc,
                    best_weights_path,
                )

    LOGGER.info("Loading checkpoint from %s...", best_weights_path)
    checkpoint = torch.load(best_weights_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Step 1: Locked Threshold Calibration on Validation Split
    LOGGER.info("Calibrating decision threshold on validation split...")
    y_val_true, y_val_prob, _ = evaluate_split(
        model, val_loader, device, use_tta=False
    )
    val_auc = float(roc_auc_score(y_val_true, y_val_prob))

    # Strict zero-leakage threshold lock
    lock = ClinicalThresholdLock.tune_on_validation(
        y_val_true=y_val_true,
        y_val_prob=y_val_prob,
        criterion="youden",
        split_name="val",
    )
    locked_tau = lock.threshold
    LOGGER.info(
        "Threshold locked: tau=%.4f (Sens: %.2f%%, Spec: %.2f%%, AUC: %.4f)",
        locked_tau,
        lock.val_metrics["sensitivity"] * 100,
        lock.val_metrics["specificity"] * 100,
        val_auc,
    )

    # Step 2: Evaluation on 100% Held-Out Unseen Test Hospital
    LOGGER.info(
        "Evaluating on unseen %s cohort (N=%d) with TTA...",
        target_name,
        len(test_ds),
    )
    y_test_true, y_test_prob, test_files = evaluate_split(
        model, test_loader, device, use_tta=True
    )

    test_report = lock.evaluate(
        y_true=y_test_true,
        y_prob=y_test_prob,
        split_name=f"test_{target_name}_loho",
        compute_calibration=True,
    )

    results_dict = test_report.to_dict()
    results_dict["fold_id"] = fold_id
    results_dict["target_hospital"] = target_name
    results_dict["model_name"] = model_name
    results_dict["validation_auc"] = round(val_auc, 6)
    results_dict["validation_threshold"] = round(locked_tau, 6)
    results_dict["test_sample_count"] = len(y_test_true)

    # Save outputs
    rep_dir = Path(report_base) / fold_id
    rep_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = rep_dir / "metrics_test.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)

    preds_path = rep_dir / "predictions_test.npz"
    np.savez_compressed(
        preds_path,
        y_true=y_test_true,
        y_prob=y_test_prob,
        filenames=np.array(test_files),
        threshold=locked_tau,
    )

    auc_est = test_report.roc_auc.estimate * 100
    auc_lo = test_report.roc_auc.ci_lower * 100
    auc_hi = test_report.roc_auc.ci_upper * 100

    sens_est = test_report.sensitivity.estimate * 100
    sens_lo = test_report.sensitivity.ci_lower * 100
    sens_hi = test_report.sensitivity.ci_upper * 100

    spec_est = test_report.specificity.estimate * 100
    spec_lo = test_report.specificity.ci_lower * 100
    spec_hi = test_report.specificity.ci_upper * 100

    prec_est = test_report.positive_predictive_value.estimate * 100
    prec_lo = test_report.positive_predictive_value.ci_lower * 100
    prec_hi = test_report.positive_predictive_value.ci_upper * 100

    acc_est = test_report.accuracy.estimate * 100
    acc_lo = test_report.accuracy.ci_lower * 100
    acc_hi = test_report.accuracy.ci_upper * 100

    t_auc = 'PASS (>=90%)' if auc_est >= 90.0 else 'DEFICIT'
    t_sens = 'PASS (>=90%)' if sens_est >= 90.0 else 'DEFICIT'
    t_spec = 'PASS (>=90%)' if spec_est >= 90.0 else 'DEFICIT'
    t_prec = 'PASS (>=90%)' if prec_est >= 90.0 else 'DEFICIT'
    t_acc = 'PASS (>=90%)' if acc_est >= 90.0 else 'DEFICIT'
    t_f1 = 'PASS (>=0.90)' if test_report.f1_score >= 0.90 else 'DEFICIT'

    lines = [
        f"# LOHO {fold_id.upper()} Report (Target: {target_name.upper()})",
        "",
        f"- **Target Unseen Hospital**: {target_name}",
        f"- **Held-Out Sample Count**: {len(y_test_true)}",
        f"- **Model Backbone**: {model_name}",
        f"- **Locked Threshold**: {locked_tau:.4f} (Calibrated on Val Split)",
        "",
        "## Key Diagnostic Metrics",
        "",
        "| Metric | Point Estimate | 95% Confidence Interval | Clinical |",
        "| :--- | :---: | :---: | :---: |",
        f"| **ROC-AUC** | **{auc_est:.2f}%** | "
        f"[{auc_lo:.2f}%, {auc_hi:.2f}%] (DeLong) | {t_auc} |",
        f"| **Sensitivity** | **{sens_est:.2f}%** | "
        f"[{sens_lo:.2f}%, {sens_hi:.2f}%] (Wilson) | {t_sens} |",
        f"| **Specificity** | **{spec_est:.2f}%** | "
        f"[{spec_lo:.2f}%, {spec_hi:.2f}%] (Wilson) | {t_spec} |",
        f"| **Precision** | **{prec_est:.2f}%** | "
        f"[{prec_lo:.2f}%, {prec_hi:.2f}%] (Wilson) | {t_prec} |",
        f"| **Accuracy** | **{acc_est:.2f}%** | "
        f"[{acc_lo:.2f}%, {acc_hi:.2f}%] (Wilson) | {t_acc} |",
        f"| **F1-Score** | **{test_report.f1_score:.4f}** | — | {t_f1} |",
        "",
        "## Calibration & Clinical Readiness",
        f"- **Expected Calibration Error (ECE)**: "
        f"{test_report.calibration.expected_calibration_error * 100:.2f}%",
        f"- **Brier Score**: {test_report.calibration.brier_score:.4f}",
        f"- **WHO TPP Triage Compliant**: {test_report.who_tpp_compliant}",
    ]
    summary_md = "\n".join(lines) + "\n"
    with open(rep_dir / "evaluation_summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)

    LOGGER.info(
        "Finished %s: AUC=%.4f [%.4f, %.4f], Acc=%.2f%%, Sens=%.2f%%, "
        "Spec=%.2f%%",
        fold_id,
        test_report.roc_auc.estimate,
        test_report.roc_auc.ci_lower,
        test_report.roc_auc.ci_upper,
        test_report.accuracy.estimate * 100,
        test_report.sensitivity.estimate * 100,
        test_report.specificity.estimate * 100,
    )
    return results_dict


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate LOHO folds."
    )
    parser.add_argument(
        "--fold",
        type=str,
        default="fold_2",
        choices=["fold_1", "fold_2", "fold_3", "all"],
        help="Fold to train: fold_1, fold_2, fold_3, or all.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="facebook/dinov2-base",
        help="Model backbone identifier.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of epochs to train.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Head learning rate.",
    )
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=3e-5,
        help="Backbone learning rate.",
    )
    parser.add_argument(
        "--train-top-k",
        type=int,
        default=4,
        help="Top-k transformer blocks to fine-tune.",
    )
    parser.add_argument(
        "--no-segmentation",
        action="store_true",
        help="Disable anatomical lung segmentation.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate existing checkpoint.",
    )
    args = parser.parse_args()

    folds = (
        ["fold_1", "fold_2", "fold_3"] if args.fold == "all" else [args.fold]
    )
    for f in folds:
        train_loho_fold(
            fold_id=f,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            train_top_k=args.train_top_k,
            segment_lungs=(not args.no_segmentation),
            eval_only=args.eval_only,
        )


if __name__ == "__main__":
    main()
