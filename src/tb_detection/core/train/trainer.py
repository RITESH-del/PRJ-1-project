"""Training loop, dataset, layer-wise LR decay, warmup, and resume."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from tb_detection.core.config import write_resolved_toml
from tb_detection.core.data.make_dataset import DEFAULT_PROCESSED_DIR
from tb_detection.core.models.registry import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    build_model,
)
from tb_detection.core.train.seeding import (
    capture_environment_metadata,
    compute_split_hash,
    make_generator,
    save_env_json,
    seed_worker,
    set_deterministic_seed,
)
from tb_detection.core.transforms.cache import TransformCache
from tb_detection.core.transforms.pipeline import (
    apply_deterministic_augmentation,
    apply_transform_mode,
    resolve_transform_mode,
)

LOGGER = logging.getLogger(__name__)
_LAYER_IDX_RE = re.compile(r"(?:encoder\.layer|blocks|layers)\.(\d+)\.")


@dataclass
class TrainConfig:
    """Configuration for model training."""

    data_dir: Path = DEFAULT_PROCESSED_DIR
    output_dir: Path = Path("models/dinov2")
    model_name: str = "facebook/dinov2-small"
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 1e-4
    freeze_backbone: bool = False
    train_top_k: int = 2
    backbone_lr: float | None = None
    layer_decay: float | None = None
    warmup_ratio: float = 0.05
    augment: bool = True
    allow_hflip: bool = False
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    device: str = "auto"
    num_workers: int = 2
    seed: int = 42
    patience: int = 3
    min_delta: float = 1e-4
    monitor_metric: str = "val_loss"
    auto_class_weights: bool = False
    pos_weight: float | None = None
    class_weights: list[float] | None = None
    dual_representation: bool = True
    transform_mode: str | None = None
    mask_mode: str | None = None
    target_size: tuple[int, int] | None = None
    pretrained_weights: Path | str | None = None
    loss_type: str = "ce"
    focal_gamma: float = 2.0
    focal_alpha: float | None = 0.65
    deterministic: bool = False
    resume_from: Path | None = None
    cache_dir: Path | None = None
    run_id: str | None = None


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance and hard-negative mining."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | list[float] | torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = torch.where(
                    targets == 1,
                    float(self.alpha),
                    float(1.0 - self.alpha),
                )
            else:
                if not isinstance(self.alpha, torch.Tensor):
                    self.alpha = torch.tensor(
                        self.alpha, device=logits.device, dtype=torch.float32
                    )
                alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        return focal_loss.mean()


class EarlyStopping:
    """Early stopping handler supporting 'min' (loss) and 'max' (AUC)."""

    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 1e-4,
        mode: str = "min",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False

    def step(self, score: float) -> bool:
        """Evaluate score; return True if improved, False otherwise."""
        if self.patience <= 0:
            return True
        if self.best_score is None:
            self.best_score = score
            return True

        if self.mode == "min":
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False


def compute_class_weights(
    dataset: TBDataset,
    pos_weight: float | None = None,
    explicit_weights: list[float] | None = None,
) -> torch.Tensor | None:
    """Compute class weights for cross-entropy loss."""
    if explicit_weights is not None:
        return torch.tensor(explicit_weights, dtype=torch.float32)

    if pos_weight is not None:
        return torch.tensor([1.0, float(pos_weight)], dtype=torch.float32)

    counts = [0, 0]
    for _, label_id in dataset.samples:
        counts[label_id] += 1
    total = sum(counts)
    if counts[0] == 0 or counts[1] == 0:
        return None
    w0 = total / (2.0 * counts[0])
    w1 = total / (2.0 * counts[1])
    return torch.tensor([w0, w1], dtype=torch.float32)


class TBDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Chest X-ray dataset supporting versioned transforms & tensor caching."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        normalize: bool = True,
        augment: bool = False,
        target_size: tuple[int, int] | None = None,
        dual_representation: bool = True,
        *,
        transform_mode: str | None = None,
        mask_mode: str | None = None,
        seed: int = 42,
        cache_dir: Path | str | None = None,
        allow_hflip: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.normalize = normalize
        self.augment = augment
        self.target_size = target_size
        self.dual_representation = dual_representation
        self.transform_mode = resolve_transform_mode(
            transform_mode,
            dual_representation=dual_representation,
            mask_mode=mask_mode,
        )
        self.seed = seed
        self.epoch = 0
        self.allow_hflip = allow_hflip
        self.cache = TransformCache(
            cache_dir,
            transform_mode=f"{self.transform_mode}_norm{int(normalize)}",
            target_size=target_size,
        )
        self.samples: list[tuple[Path, int]] = []
        self._load_samples()

    def set_epoch(self, epoch: int) -> None:
        """Update epoch index for deterministic per-epoch augmentation."""
        self.epoch = int(epoch)

    def _load_samples(self) -> None:
        split_dir = self.data_dir / self.split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory does not exist: {split_dir}"
            )

        for label_name, label_id in sorted(LABEL_TO_ID.items()):
            label_dir = split_dir / label_name
            if not label_dir.is_dir():
                continue
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                for img_path in sorted(label_dir.glob(ext)):
                    self.samples.append((img_path, label_id))

        if not self.samples:
            raise ValueError(f"No valid images found in {split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_uint8_image(self, img_path: Path) -> np.ndarray:
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image at {img_path}")
        if self.target_size is not None and image.shape != self.target_size:
            target_h, target_w = self.target_size
            image = cv2.resize(
                image, (target_w, target_h), interpolation=cv2.INTER_AREA
            )
        return image

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        img_path, label_id = self.samples[idx]
        use_aug = self.split == "train" and self.augment
        if not use_aug:
            arr = self.cache.get_or_compute(
                img_path,
                lambda: apply_transform_mode(
                    self._load_uint8_image(img_path),
                    transform_mode=self.transform_mode,
                    normalize=self.normalize,
                ),
            )
        else:
            image = self._load_uint8_image(img_path)
            sample_seed = self.seed + (self.epoch * 1_000_003) + idx
            rng = np.random.default_rng(sample_seed)
            image = apply_deterministic_augmentation(
                image, rng, allow_hflip=self.allow_hflip
            )
            arr = apply_transform_mode(
                image,
                transform_mode=self.transform_mode,
                normalize=self.normalize,
            )

        return torch.from_numpy(arr.copy()).float(), label_id, str(img_path)


def _infer_transformer_depth(model: nn.Module) -> int:
    max_idx = -1
    for name, _ in model.named_parameters():
        m = _LAYER_IDX_RE.search(name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def _setup_layer_decay_optimizer(
    model: nn.Module,
    config: TrainConfig,
    base_backbone_lr: float,
    layer_decay: float,
) -> torch.optim.Optimizer:
    num_layers = _infer_transformer_depth(model)
    grouped: dict[float, list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name or "head" in name:
            lr = config.learning_rate
        else:
            m = _LAYER_IDX_RE.search(name)
            if m and num_layers > 0:
                layer_idx = int(m.group(1))
                exponent = num_layers - 1 - layer_idx
                lr = base_backbone_lr * (layer_decay**exponent)
            elif "layernorm" in name or "norm" in name:
                lr = base_backbone_lr
            else:
                lr = base_backbone_lr * (layer_decay ** max(1, num_layers))
        grouped.setdefault(lr, []).append(param)

    param_groups = [
        {"params": params, "lr": lr} for lr, params in sorted(grouped.items())
    ]
    return torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)


def _split_head_and_backbone_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    head_param_ids: set[int] = set()
    if hasattr(model, "get_classifier"):
        clf = model.get_classifier()  # type: ignore[operator]
        if isinstance(clf, nn.Module):
            head_param_ids = {id(p) for p in clf.parameters()}
        elif isinstance(clf, nn.Parameter):
            head_param_ids = {id(clf)}

    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in head_param_ids or "classifier" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)
    return backbone_params, head_params


def _setup_optimizer(
    model: nn.Module, config: TrainConfig
) -> torch.optim.Optimizer:
    """Create AdamW optimizer with differential LR or ViT layer decay."""
    if config.freeze_backbone or config.train_top_k <= 0:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params, lr=config.learning_rate, weight_decay=config.weight_decay
        )
    backbone_lr = (
        config.backbone_lr
        if config.backbone_lr is not None
        else config.learning_rate * 0.1
    )
    if (
        config.layer_decay is not None
        and 0.0 < config.layer_decay < 1.0
        and _infer_transformer_depth(model) > 0
    ):
        return _setup_layer_decay_optimizer(
            model, config, backbone_lr, config.layer_decay
        )

    backbone_params, head_params = _split_head_and_backbone_params(model)
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append(
            {"params": head_params, "lr": config.learning_rate}
        )

    return torch.optim.AdamW(
        param_groups,
        weight_decay=config.weight_decay,
    )


def _setup_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    if epochs <= 1 or warmup_ratio <= 0.0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=1e-6
        )
    warmup_epochs = max(1, min(epochs - 1, int(round(epochs * warmup_ratio))))
    cosine_epochs = max(1, epochs - warmup_epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=1e-6
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


def _build_criterion(
    config: TrainConfig,
    train_ds: TBDataset,
    device: torch.device,
) -> nn.Module:
    weights: torch.Tensor | None = None
    if config.auto_class_weights:
        weights = compute_class_weights(train_ds)
        if weights is not None:
            weights = weights.to(device)
    elif config.pos_weight is not None:
        weights = compute_class_weights(train_ds, pos_weight=config.pos_weight)
        if weights is not None:
            weights = weights.to(device)
    elif config.class_weights is not None:
        weights = compute_class_weights(
            train_ds, explicit_weights=config.class_weights
        )
        if weights is not None:
            weights = weights.to(device)

    if config.loss_type == "focal":
        return FocalLoss(
            gamma=config.focal_gamma,
            alpha=config.focal_alpha,
            label_smoothing=config.label_smoothing,
        )

    return nn.CrossEntropyLoss(
        weight=weights, label_smoothing=config.label_smoothing
    )


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    max_grad_norm: float = 1.0,
) -> tuple[float, float]:
    """Train the model for one epoch; return ``(average_loss, accuracy)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_cuda = device.type == "cuda"

    for images, labels, _ in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_cuda):
            outputs = model(pixel_values=images)
            logits = outputs.logits
            loss = criterion(logits, labels)

        if scaler is not None and use_cuda:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm
                )
            optimizer.step()

        running_loss += float(loss.item()) * images.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))

    avg_loss = running_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def validate_epoch_with_auc(
    model: nn.Module,
    dataloader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """Validate model; return ``(average_loss, accuracy, roc_auc)``."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_targets: list[int] = []
    all_probs: list[float] = []
    use_cuda = device.type == "cuda"

    with torch.no_grad():
        for images, labels, _ in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                outputs = model(pixel_values=images)
                logits = outputs.logits
                loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)[:, LABEL_TO_ID["TB"]]
            running_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))
            all_targets.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    avg_loss = running_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    try:
        val_auc = (
            float(roc_auc_score(all_targets, all_probs))
            if len(set(all_targets)) > 1
            else 0.5
        )
    except ValueError:
        val_auc = 0.5
    return avg_loss, accuracy, val_auc


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Validate model on dataloader; return ``(average_loss, accuracy)``."""
    avg_loss, accuracy, _ = validate_epoch_with_auc(
        model, dataloader, criterion, device
    )
    return avg_loss, accuracy


def get_device(requested: str = "auto") -> torch.device:
    """Resolve compute device based on request and availability."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _write_status_json(
    output_dir: Path,
    *,
    run_id: str,
    state: str,
    epoch: int,
    epochs_total: int,
    val_auc: float,
    train_loss: float,
    message: str = "",
) -> None:
    gpu_mem = (
        int(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if torch.cuda.is_available()
        else 0
    )
    payload = {
        "run_id": run_id,
        "state": state,
        "epoch": epoch,
        "epochs_total": epochs_total,
        "val_auc": round(float(val_auc), 6),
        "train_loss": round(float(train_loss), 6),
        "eta_seconds": 0,
        "gpu_mem_mb": gpu_mem,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "message": message,
    }
    (output_dir / "status.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def _save_run_provenance(
    config: TrainConfig,
    train_ds: TBDataset,
    val_ds: TBDataset,
    transform_mode: str,
) -> None:
    resolved_dict: dict[str, dict[str, Any]] = {
        "train": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(config).items()
        }
    }
    resolved_dict["train"]["transform_mode"] = transform_mode
    config_hash = write_resolved_toml(
        resolved_dict, config.output_dir / "config.resolved.toml"
    )
    split_items = [
        (p.relative_to(config.data_dir).as_posix(), "train")
        for p, _ in train_ds.samples
    ] + [
        (p.relative_to(config.data_dir).as_posix(), "val")
        for p, _ in val_ds.samples
    ]
    split_hash = compute_split_hash(split_items)
    env_meta = capture_environment_metadata(
        seed=config.seed,
        deterministic=config.deterministic,
        split_hash=split_hash,
        config_hash=config_hash,
    )
    save_env_json(env_meta, config.output_dir / "env.json")


def train_model(
    config: TrainConfig,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Execute complete training pipeline with checkpointing and provenance."""
    set_deterministic_seed(config.seed, deterministic=config.deterministic)
    device = get_device(config.device)
    LOGGER.info("Using compute device: %s", device)

    eff_mode = resolve_transform_mode(
        config.transform_mode,
        dual_representation=config.dual_representation,
        mask_mode=config.mask_mode,
        model_name=config.model_name,
    )

    train_ds = TBDataset(
        config.data_dir,
        split="train",
        augment=config.augment,
        target_size=config.target_size,
        dual_representation=config.dual_representation,
        transform_mode=eff_mode,
        seed=config.seed,
        cache_dir=config.cache_dir,
        allow_hflip=config.allow_hflip,
    )
    val_ds = TBDataset(
        config.data_dir,
        split="val",
        augment=False,
        target_size=config.target_size,
        dual_representation=config.dual_representation,
        transform_mode=eff_mode,
        seed=config.seed,
        cache_dir=config.cache_dir,
    )

    loader_gen = make_generator(config.seed)
    worker_fn = seed_worker if config.num_workers > 0 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=worker_fn,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=worker_fn,
    )

    model = build_model(
        model_name=config.model_name,
        num_labels=2,
        freeze_backbone=config.freeze_backbone,
        train_top_k=config.train_top_k,
        pretrained_weights=config.pretrained_weights,
    ).to(device)

    optimizer = _setup_optimizer(model, config)
    scheduler = _setup_scheduler(optimizer, config.epochs, config.warmup_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = _build_criterion(config, train_ds, device)
    monitor_mode = "max" if config.monitor_metric == "val_auc" else "min"
    early_stopping = EarlyStopping(
        patience=config.patience,
        min_delta=config.min_delta,
        mode=monitor_mode,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    _save_run_provenance(config, train_ds, val_ds, eff_mode)

    best_model_path = config.output_dir / "best_model.pt"
    last_ckpt_path = config.output_dir / "last_checkpoint.pt"
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
    }
    start_epoch = 1
    run_id = config.run_id or config.output_dir.name

    resume_path = config.resume_from
    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        saved_sched = ckpt.get("scheduler_state_dict")
        saved_cls = ckpt.get("scheduler_class")
        if saved_sched is not None and (
            saved_cls is None or saved_cls == type(scheduler).__name__
        ):
            scheduler.load_state_dict(saved_sched)
        if "history" in ckpt:
            history = ckpt["history"]
        early_stopping.best_score = ckpt.get("best_score")
        early_stopping.counter = int(ckpt.get("early_stopping_counter", 0))
        start_epoch = int(ckpt["epoch"]) + 1
        LOGGER.info(
            "Resumed training from %s at epoch %d", resume_path, start_epoch
        )

    val_loss, val_acc, val_auc = 0.0, 0.0, 0.5
    for epoch in range(start_epoch, config.epochs + 1):
        train_ds.set_epoch(epoch)
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler=scaler,
        )
        scheduler.step()
        val_loss, val_acc, val_auc = validate_epoch_with_auc(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        LOGGER.info(
            "Epoch %02d/%02d - Train Loss: %.4f, Acc: %.4f | "
            "Val Loss: %.4f, Acc: %.4f, AUC: %.4f",
            epoch,
            config.epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_auc,
        )

        monitor_val = (
            val_auc if config.monitor_metric == "val_auc" else val_loss
        )
        is_best = early_stopping.step(monitor_val)
        if is_best:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_auc": val_auc,
                    "model_name": config.model_name,
                    "transform_mode": eff_mode,
                },
                best_model_path,
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_class": type(scheduler).__name__,
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "best_score": early_stopping.best_score,
                "early_stopping_counter": early_stopping.counter,
                "model_name": config.model_name,
                "transform_mode": eff_mode,
            },
            last_ckpt_path,
        )
        _write_status_json(
            config.output_dir,
            run_id=run_id,
            state="running",
            epoch=epoch,
            epochs_total=config.epochs,
            val_auc=val_auc,
            train_loss=train_loss,
        )

        if early_stopping.early_stop:
            LOGGER.info(
                "Early stopping triggered at epoch %02d (patience=%d)",
                epoch,
                config.patience,
            )
            break

    final_model_path = config.output_dir / "final_model.pt"
    torch.save(
        {
            "epoch": len(history["train_loss"]),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_auc": val_auc,
            "model_name": config.model_name,
            "transform_mode": eff_mode,
        },
        final_model_path,
    )
    if best_model_path.exists():
        checkpoint = torch.load(
            best_model_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])

    if hasattr(model, "save_pretrained"):
        model.save_pretrained(config.output_dir)  # type: ignore[operator]
    _write_status_json(
        config.output_dir,
        run_id=run_id,
        state="complete",
        epoch=len(history["train_loss"]),
        epochs_total=config.epochs,
        val_auc=val_auc,
        train_loss=history["train_loss"][-1] if history["train_loss"] else 0.0,
    )
    return model, history


def main() -> None:
    """Entry point for standalone execution."""
    logging.basicConfig(level=logging.INFO)
    train_model(TrainConfig())


__all__ = [
    "EarlyStopping",
    "FocalLoss",
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "TBDataset",
    "TrainConfig",
    "build_model",
    "compute_class_weights",
    "get_device",
    "main",
    "train_model",
    "train_one_epoch",
    "validate_epoch",
    "validate_epoch_with_auc",
]
