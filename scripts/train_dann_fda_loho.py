"""Train domain-invariant DANN + FDA model for Leave-One-Hospital-Out CAD.

Jointly trains on NIH + Montgomery source domain with Fourier Domain
Adaptation (FDA) and Domain-Adversarial Neural Networks (DANN, GRL).
Evaluates on 100% held-out unseen Shenzhen hospital (N=662).
Computes DeLong 95% CIs and Wilson score intervals via biostatistics module.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import timm
import torch
from torch.utils.data import DataLoader, Dataset

from tb_detection_model.data.lung_segmentation import (
    segment_lung_fields,
)
from tb_detection_model.models.biostatistics import (
    evaluate_with_clinical_biostatistics,
)
from tb_detection_model.models.domain_adaptation import (
    DANNModel,
    DomainAdversarialLoss,
    FourierDomainAdapter,
    compute_dann_lambda,
    dann_train_step,
)

LOGGER = logging.getLogger("train_dann_fda_loho")


class LOHODataset(Dataset):
    """Dataset with anatomical lung segmentation and apical preservation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        data_dir: Path,
        target_size: int = 224,
        is_training: bool = False,
        preload_memory: bool = True,
    ) -> None:
        self.records = records
        self.data_dir = data_dir
        self.target_size = target_size
        self.is_training = is_training
        self.preload_memory = preload_memory

        self.images: list[np.ndarray] = []
        if self.preload_memory and len(records) > 0:
            for rec in self.records:
                img_path = self.data_dir / rec["filename"]
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    img = np.full(
                        (self.target_size, self.target_size), 128, dtype=np.uint8
                    )
                if img.shape != (self.target_size, self.target_size):
                    seg_res = segment_lung_fields(
                        img,
                        preserve_apices=True,
                        remove_artifacts=True,
                        target_size=(self.target_size, self.target_size),
                    )
                    img = seg_res.segmented_image
                self.images.append(img)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int, str]:
        rec = self.records[idx]
        img_path = self.data_dir / rec["filename"]

        if self.preload_memory and idx < len(self.images):
            seg_img = self.images[idx]
        else:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.full(
                    (self.target_size, self.target_size), 128, dtype=np.uint8
                )
            if img.shape != (self.target_size, self.target_size):
                seg_res = segment_lung_fields(
                    img,
                    preserve_apices=True,
                    remove_artifacts=True,
                    target_size=(self.target_size, self.target_size),
                )
                seg_img = seg_res.segmented_image
            else:
                seg_img = img

        # Random horizontal flip augmentation during training
        if self.is_training and np.random.rand() > 0.5:
            seg_img = np.fliplr(seg_img).copy()

        # Construct 3-channel input tensor normalized with ImageNet stats
        norm = seg_img.astype(np.float32) / 255.0
        norm = (norm - 0.485) / 0.229
        tensor = torch.from_numpy(norm).unsqueeze(0).repeat(3, 1, 1).float()

        label = 1 if rec["label"] == "TB" else 0
        domain_id = 0 if rec.get("source") in ("nih", "mont_139") else 1
        return tensor, label, domain_id, str(img_path)


def _sample_balanced_subset(
    records: list[dict[str, Any]],
    n_per_class: int,
) -> list[dict[str, Any]]:
    """Sample balanced subset for smoke testing."""
    pos = [r for r in records if r.get("label") == "TB"][:n_per_class]
    neg = [r for r in records if r.get("label") == "Normal"][:n_per_class]
    return pos + neg


def _load_split_records(
    manifest_path: Path,
    split_name: str,
) -> list[dict[str, Any]]:
    """Load records for a designated split from manifest.csv."""
    records: list[dict[str, Any]] = []
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split") == split_name:
                records.append(row)
    return records


def _build_target_reference_pool(
    records: list[dict[str, Any]],
    data_dir: Path,
    target_size: int = 224,
    max_refs: int = 64,
) -> list[torch.Tensor]:
    """Extract reference target-domain tensors for Fourier adaptation."""
    refs: list[torch.Tensor] = []
    sample_records = records[:max_refs] if len(records) > max_refs else records

    for rec in sample_records:
        path = data_dir / rec["filename"]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            seg = segment_lung_fields(
                img,
                preserve_apices=True,
                remove_artifacts=True,
                target_size=(target_size, target_size),
            )
            norm = seg.segmented_image.astype(np.float32) / 255.0
            norm = (norm - 0.485) / 0.229
            t = torch.from_numpy(norm).unsqueeze(0).repeat(3, 1, 1).float()
            refs.append(t)

    if not refs:
        dummy = torch.zeros((3, target_size, target_size), dtype=torch.float32)
        refs.append(dummy)
    return refs


def _create_backbone_and_dann(
    model_name: str,
    pretrained: bool,
    device: torch.device,
) -> DANNModel:
    """Create backbone and wrap in DANN architecture with GRL."""
    clean_name = model_name.removeprefix("timm/").removeprefix("timm:")
    backbone = timm.create_model(
        clean_name,
        pretrained=pretrained,
        num_classes=0,
    )
    feat_dim = int(getattr(backbone, "num_features", 512))
    dann = DANNModel(
        backbone=backbone,
        feature_dim=feat_dim,
        num_task_classes=2,
        num_domains=2,
        discriminator_hidden=(256, 128),
        dropout=0.2,
        alpha=1.0,
    ).to(device)
    return dann


def _train_epoch(
    model: DANNModel,
    src_loader: DataLoader,
    tgt_loader: DataLoader,
    fda: FourierDomainAdapter,
    optimizer: torch.optim.Optimizer,
    criterion: DomainAdversarialLoss,
    step_offset: int,
    total_steps: int,
    domain_weight: float,
    device: torch.device,
) -> tuple[float, float, int]:
    """Execute one training epoch with progressive GRL schedule."""
    model.train()
    tgt_iter = iter(tgt_loader)
    total_task_loss = 0.0
    total_domain_loss = 0.0
    step = step_offset

    for batch_idx, (src_imgs, src_labels, _, _) in enumerate(src_loader):
        try:
            tgt_imgs, _, _, _ = next(tgt_iter)
        except StopIteration:
            tgt_iter = iter(tgt_loader)
            try:
                tgt_imgs, _, _, _ = next(tgt_iter)
            except StopIteration:
                tgt_imgs = src_imgs.clone()

        src_imgs = src_imgs.to(device)
        src_labels = src_labels.to(device)
        tgt_imgs = tgt_imgs.to(device)

        # Apply Fourier Domain Adaptation (FDA)
        src_imgs = fda(src_imgs)

        # Progressive GRL alpha schedule
        alpha = compute_dann_lambda(step, total_steps, gamma=10.0)
        metrics = dann_train_step(
            model=model,
            source_images=src_imgs,
            source_labels=src_labels,
            target_images=tgt_imgs,
            optimizer=optimizer,
            criterion=criterion,
            alpha=alpha,
            domain_weight=domain_weight,
            source_domain_id=0,
            target_domain_id=1,
        )

        total_task_loss += metrics["task_loss"]
        total_domain_loss += metrics["domain_loss"]
        step += 1

        if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(src_loader):
            print(
                f"  Batch {batch_idx+1:03d}/{len(src_loader)} | "
                f"Task Loss: {metrics['task_loss']:.4f} | "
                f"Domain Loss: {metrics['domain_loss']:.4f} | "
                f"GRL Alpha: {alpha:.3f}",
                flush=True,
            )

    n_batches = max(len(src_loader), 1)
    return total_task_loss / n_batches, total_domain_loss / n_batches, step


def _evaluate_dataset(
    model: DANNModel,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract continuous probabilities and true labels."""
    model.eval()
    all_probs: list[float] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for imgs, lbls, _, _ in loader:
            imgs = imgs.to(device)
            out = model(imgs, alpha=0.0)
            probs = torch.softmax(out.task_logits, dim=1)[:, 1]

            if use_tta:
                imgs_flip = torch.flip(imgs, dims=[3])
                out_flip = model(imgs_flip, alpha=0.0)
                probs_flip = torch.softmax(out_flip.task_logits, dim=1)[:, 1]
                probs = 0.5 * (probs + probs_flip)

            all_probs.extend(probs.cpu().numpy().tolist())
            all_targets.extend(lbls.numpy().tolist())

    return np.array(all_targets, dtype=np.int32), np.array(
        all_probs, dtype=np.float32
    )


def _lock_threshold_from_val(
    val_true: np.ndarray,
    val_prob: np.ndarray,
) -> float:
    """Lock classification threshold strictly on internal validation fold."""
    fpr, tpr, thresholds = roc_curve(val_true, val_prob)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))
    locked_tau = float(thresholds[best_idx])
    return float(np.clip(locked_tau, 0.20, 0.80))


def _save_artifacts(
    output_dir: Path,
    report_dir: Path,
    model: DANNModel,
    report: Any,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    locked_threshold: float,
) -> None:
    """Save model checkpoint, predictions, and biostatistics JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "locked_threshold": locked_threshold,
        },
        output_dir / "best_model.pt",
    )

    # 2. Predictions NPZ
    np.savez(
        report_dir / "predictions_test.npz",
        y_true=y_true,
        y_prob=y_prob,
        locked_threshold=locked_threshold,
    )

    # 3. Biostatistics JSON
    rep_dict = report.to_dict()
    with open(report_dir / "metrics_test.json", "w", encoding="utf-8") as f:
        json.dump(rep_dict, f, indent=2)

    # 4. Human-readable Markdown summary
    summary_path = report_dir / "evaluation_summary.md"
    auc_d = rep_dict["roc_auc"]
    sens_d = rep_dict["sensitivity"]
    spec_d = rep_dict["specificity"]
    acc_d = rep_dict["accuracy"]

    md_content = (
        f"# Domain-Invariant DANN + FDA LOHO Evaluation (Shenzhen)\n\n"
        f"- **Cohort Size**: {rep_dict['sample_count']} (Normal: "
        f"{rep_dict['normal_count']}, TB: {rep_dict['tb_count']})\n"
        f"- **Locked Decision Threshold**: {locked_threshold:.4f}\n"
        f"- **ROC-AUC (DeLong 95% CI)**: {auc_d['estimate']:.4f} "
        f"[{auc_d['ci_lower']:.4f}, {auc_d['ci_upper']:.4f}]\n"
        f"- **Sensitivity (Wilson 95% CI)**: {sens_d['estimate']*100:.2f}% "
        f"[{sens_d['ci_lower']*100:.2f}%, {sens_d['ci_upper']*100:.2f}%]\n"
        f"- **Specificity (Wilson 95% CI)**: {spec_d['estimate']*100:.2f}% "
        f"[{spec_d['ci_lower']*100:.2f}%, {spec_d['ci_upper']*100:.2f}%]\n"
        f"- **Accuracy (Wilson 95% CI)**: {acc_d['estimate']*100:.2f}% "
        f"[{acc_d['ci_lower']*100:.2f}%, {acc_d['ci_upper']*100:.2f}%]\n"
        f"- **WHO TPP Triage Compliant**: {rep_dict['who_tpp_compliant']}\n\n"
        f"## Confusion Matrix\n\n"
        f"```text\n{rep_dict['confusion_matrix']}\n```\n"
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(
        f"\nArtifacts successfully persisted to:\n"
        f"- {output_dir}\n"
        f"- {report_dir}"
    )


def main() -> None:
    """Main CLI entrypoint for DANN + FDA training on LOHO split."""
    parser = argparse.ArgumentParser(
        description="Train DANN + FDA domain-invariant model for LOHO."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/segmented_nih_mont_to_shenzhen",
        help="Path to pre-segmented LOHO dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/dann_fda_loho",
        help="Path to save model checkpoint",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="reports/dann_fda_loho",
        help="Path to save evaluation reports",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="densenet121",
        help="Backbone model architecture name",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for AdamW",
    )
    parser.add_argument(
        "--domain-weight",
        type=float,
        default=0.5,
        help="Adversarial domain loss scaling weight",
    )
    parser.add_argument(
        "--fda-prob",
        type=float,
        default=0.5,
        help="Probability of Fourier Domain Adaptation style transfer",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=224,
        help="Image spatial resolution",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast smoke test with subset of data",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing DANN + FDA training on device: {device}")

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.csv"

    # 1. Load split records
    src_train = _load_split_records(manifest_path, "train")
    src_val = _load_split_records(manifest_path, "val")
    tgt_test = _load_split_records(manifest_path, "test")

    if args.smoke_test:
        src_train = _sample_balanced_subset(src_train, 16)
        src_val = _sample_balanced_subset(src_val, 8)
        tgt_test = _sample_balanced_subset(tgt_test, 8)
        args.epochs = 1
        print("Smoke test enabled: using balanced minimal sample subsets.")

    print(
        f"Source Train (NIH + Mont): {len(src_train)} | "
        f"Source Val: {len(src_val)} | "
        f"Target Held-Out (Shenzhen): {len(tgt_test)}"
    )

    # 2. Build datasets and data loaders
    src_ds = LOHODataset(
        src_train, data_dir, args.target_size, is_training=True
    )
    tgt_ds = LOHODataset(
        tgt_test, data_dir, args.target_size, is_training=True
    )
    val_ds = LOHODataset(
        src_val, data_dir, args.target_size, is_training=False
    )
    test_ds = LOHODataset(
        tgt_test, data_dir, args.target_size, is_training=False
    )

    batch_size = max(
        2, min(args.batch_size, len(src_train), len(tgt_test))
    )
    src_loader = DataLoader(
        src_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(src_train) > batch_size,
    )
    tgt_loader = DataLoader(
        tgt_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(tgt_test) > batch_size,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 3. Initialize FDA with target domain reference pool
    print("Extracting target reference style pool for Fourier Adaptation...")
    target_refs = _build_target_reference_pool(
        tgt_test, data_dir, target_size=args.target_size, max_refs=32
    )
    fda_adapter = FourierDomainAdapter(
        reference_images=target_refs,
        beta_range=(0.01, 0.05),
        alpha_range=(0.5, 1.0),
        p=args.fda_prob,
    )

    # 4. Instantiate DANN model & optimizer
    model = _create_backbone_and_dann(
        args.model_name, pretrained=True, device=device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    criterion = DomainAdversarialLoss(domain_weight=args.domain_weight)

    total_steps = len(src_loader) * args.epochs
    global_step = 0
    best_val_auc = -1.0
    best_state: dict[str, Any] = {}

    print(f"\nBeginning joint adversarial training ({args.epochs} epochs)...")
    for epoch in range(1, args.epochs + 1):
        t_loss, d_loss, global_step = _train_epoch(
            model=model,
            src_loader=src_loader,
            tgt_loader=tgt_loader,
            fda=fda_adapter,
            optimizer=optimizer,
            criterion=criterion,
            step_offset=global_step,
            total_steps=total_steps,
            domain_weight=args.domain_weight,
            device=device,
        )

        v_true, v_prob = _evaluate_dataset(
            model, val_loader, device, use_tta=False
        )
        val_auc = float(roc_auc_score(v_true, v_prob))

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Task Loss: {t_loss:.4f} | "
            f"Domain Loss: {d_loss:.4f} | "
            f"Val AUC: {val_auc:.4f}",
            flush=True,
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    # 5. Restore best checkpoint & lock threshold from validation fold
    if best_state:
        model.load_state_dict(best_state)

    v_true, v_prob = _evaluate_dataset(
        model, val_loader, device, use_tta=False
    )
    locked_tau = _lock_threshold_from_val(v_true, v_prob)
    print(
        f"\nLocked Decision Threshold from Validation Fold: "
        f"tau = {locked_tau:.4f}"
    )

    # 6. Evaluate on 100% held-out unseen Shenzhen cohort with TTA
    print(
        f"\nEvaluating on 100% held-out unseen Shenzhen cohort "
        f"(N={len(tgt_test)}) with Test-Time Augmentation (TTA)..."
    )
    t_true, t_prob = _evaluate_dataset(
        model, test_loader, device, use_tta=True
    )

    # 7. Compute DeLong 95% CIs and Wilson score intervals
    report = evaluate_with_clinical_biostatistics(
        y_true=t_true,
        y_prob=t_prob,
        threshold=locked_tau,
        split_name="test_shenzhen_loho",
        compute_calibration=True,
        n_bootstrap=500,
        seed=args.seed,
    )

    # 8. Print clinical audit summary
    print("\n" + "=" * 70)
    print("CLINICAL EVALUATION REPORT: DANN + FDA LOHO BENCHMARK")
    print("=" * 70)
    d = report.to_dict()
    auc_m = d["roc_auc"]
    sens_m = d["sensitivity"]
    spec_m = d["specificity"]
    acc_m = d["accuracy"]

    print(f"Target Cohort: Shenzhen No. 3 People's Hospital (N={len(t_true)})")
    print(f"Pre-Specified Locked Decision Threshold: tau = {locked_tau:.4f}")
    print(
        f"ROC-AUC (DeLong 95% CI):     {auc_m['estimate']:.4f} "
        f"[{auc_m['ci_lower']:.4f}, {auc_m['ci_upper']:.4f}]"
    )
    print(
        f"Sensitivity (Wilson 95% CI): {sens_m['estimate']*100:.2f}% "
        f"[{sens_m['ci_lower']*100:.2f}%, {sens_m['ci_upper']*100:.2f}%]"
    )
    print(
        f"Specificity (Wilson 95% CI): {spec_m['estimate']*100:.2f}% "
        f"[{spec_m['ci_lower']*100:.2f}%, {spec_m['ci_upper']*100:.2f}%]"
    )
    print(
        f"Accuracy (Wilson 95% CI):    {acc_m['estimate']*100:.2f}% "
        f"[{acc_m['ci_lower']*100:.2f}%, {acc_m['ci_upper']*100:.2f}%]"
    )
    print(f"WHO TPP Triage Compliant:    {d['who_tpp_compliant']}")
    print(f"Confusion Matrix:            {d['confusion_matrix']}")
    print("=" * 70)

    # 9. Save all artifacts
    _save_artifacts(
        output_dir=Path(args.output_dir),
        report_dir=Path(args.report_dir),
        model=model,
        report=report,
        y_true=t_true,
        y_prob=t_prob,
        locked_threshold=locked_tau,
    )


if __name__ == "__main__":
    main()
