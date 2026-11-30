"""Unified config-driven experiment runner for Approaches 1, 2, 3, and 4."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from tb_detection.core.data.fda import fourier_amplitude_mix
from tb_detection.core.data.patient import anonymize_patient_id
from tb_detection.core.data.validate import validate_split_ref
from tb_detection.core.eval.explainability import generate_cam_overlay
from tb_detection.core.eval.harness import RunMetadata, evaluate_run
from tb_detection.core.eval.metrics import PREDICTIONS_CSV_COLUMNS
from tb_detection.core.models.registry import LABEL_TO_ID, build_model
from tb_detection.core.models.vlm import CLIP_MEAN, CLIP_STD, is_openclip_model
from tb_detection.core.tracking.registry import ensure_run_dir
from tb_detection.core.train.domain import DANNHelper, GroupDROState
from tb_detection.core.train.seeding import (
    make_generator,
    seed_worker,
    set_deterministic_seed,
)
from tb_detection.core.train.trainer import (
    FocalLoss,
    TrainConfig,
    _setup_optimizer,
    _setup_scheduler,
    get_device,
)
from tb_detection.core.transforms.pipeline import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_augmentation_pipeline,
    apply_transform_mode,
    get_default_target_size,
    normalize_xray,
    normalize_xrv,
    resize_with_padding,
)

LOGGER = logging.getLogger(__name__)
_IMAGE_CACHE: dict[tuple[str, int, int], np.ndarray] = {}


def _get_cached_resized_image(
    path: Path, target_size: tuple[int, int]
) -> np.ndarray:
    key = (str(path), target_size[0], target_size[1])
    cached = _IMAGE_CACHE.get(key)
    if cached is not None:
        return cached
    real = os.path.realpath(path)
    img = cv2.imread(real, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = np.zeros(target_size, dtype=np.uint8)
    if img.shape[:2] != target_size:
        img = resize_with_padding(img, target_size)
    if len(_IMAGE_CACHE) >= 9000:
        _IMAGE_CACHE.clear()
    _IMAGE_CACHE[key] = img
    return img


@dataclass
class ExperimentConfig:
    """Complete config-driven specification for one training/eval run."""

    run_id: str
    approach: str
    split_ref_path: Path
    results_root: Path = Path("results")
    model_name: str = "facebook/dinov2-small"
    pretraining: str = "selfsup"
    transform_mode: str = "auto"
    augmentation: str = "clahe"
    finetune_depth: str = "last2"
    loss_type: str = "ce_weighted"
    source_balanced_sampling: bool = True
    domain_technique: str = "baseline"
    use_lung_mask_crop: bool = False
    use_tta: bool = False
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = 1e-4
    backbone_lr: float = 1e-5
    layer_decay: float = 0.75
    warmup_ratio: float = 0.05
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    patience: int = 5
    target_size: tuple[int, int] | None = None
    num_workers: int = 2
    seed: int = 42
    n_bootstrap: int = 200
    contaminated_sources: tuple[str, ...] = ()
    reproduction_status: str = "original"
    max_train_samples: int | None = None
    source_config_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_toml(cls, toml_path: Path) -> ExperimentConfig:
        """Load ExperimentConfig from a TOML file."""
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        exp = raw.get("experiment", raw)
        tsize = exp.get("target_size")
        size_pair = (int(tsize[0]), int(tsize[1])) if tsize else None
        contam = tuple(str(x) for x in exp.get("contaminated_sources", []))
        return cls(
            run_id=str(exp["run_id"]),
            approach=str(exp["approach"]),
            split_ref_path=Path(exp["split_ref_path"]),
            results_root=Path(exp.get("results_root", "results")),
            model_name=str(exp["model_name"]),
            pretraining=str(exp.get("pretraining", "imagenet")),
            transform_mode=str(exp.get("transform_mode", "auto")),
            augmentation=str(exp.get("augmentation", "clahe")),
            finetune_depth=str(exp.get("finetune_depth", "full")),
            loss_type=str(exp.get("loss_type", "ce_weighted")),
            source_balanced_sampling=bool(
                exp.get("source_balanced_sampling", True)
            ),
            domain_technique=str(exp.get("domain_technique", "baseline")),
            use_lung_mask_crop=bool(exp.get("use_lung_mask_crop", False)),
            use_tta=bool(exp.get("use_tta", False)),
            epochs=int(exp.get("epochs", 8)),
            batch_size=int(exp.get("batch_size", 32)),
            learning_rate=float(exp.get("learning_rate", 1e-4)),
            backbone_lr=float(exp.get("backbone_lr", 1e-5)),
            layer_decay=float(exp.get("layer_decay", 0.75)),
            warmup_ratio=float(exp.get("warmup_ratio", 0.05)),
            weight_decay=float(exp.get("weight_decay", 0.05)),
            label_smoothing=float(exp.get("label_smoothing", 0.05)),
            patience=int(exp.get("patience", 5)),
            target_size=size_pair,
            num_workers=int(exp.get("num_workers", 2)),
            seed=int(exp.get("seed", 42)),
            n_bootstrap=int(exp.get("n_bootstrap", 200)),
            contaminated_sources=contam,
            reproduction_status=str(
                exp.get("reproduction_status", "original")
            ),
            max_train_samples=exp.get("max_train_samples"),
            source_config_path=str(toml_path),
            extra=dict(raw),
        )


def _apply_intensity_standardization(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, (2.0, 98.0))
    if hi - lo < 1e-5:
        return image
    clipped = np.clip(image.astype(np.float32), lo, hi)
    scaled = (clipped - lo) / (hi - lo) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _apply_style_rand(
    image: np.ndarray,
    ref_images: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    if ref_images and float(rng.uniform(0.0, 1.0)) < 0.5:
        ref = ref_images[int(rng.integers(0, len(ref_images)))]
        return fourier_amplitude_mix(
            image, ref, beta=float(rng.uniform(0.02, 0.08)), alpha=0.5
        )
    return image


def _prewarm_dataset_cache(
    rows: list[dict[str, str]],
    processed_dir: Path,
    target_size: tuple[int, int],
) -> None:
    if len(rows) > 8500:
        return
    for r in rows:
        _get_cached_resized_image(processed_dir / r["filename"], target_size)


class ManifestSplitDataset(Dataset[tuple[torch.Tensor, int, int, str]]):
    """Dataset reading strictly from ``manifest.csv`` + ``split_ref.json``."""

    def __init__(
        self,
        manifest_rows: list[dict[str, str]],
        processed_dir: Path,
        *,
        split: str,
        target_size: tuple[int, int],
        transform_mode: str,
        augmentation: str,
        domain_technique: str,
        use_lung_mask_crop: bool,
        seed: int,
    ) -> None:
        self.rows = [r for r in manifest_rows if r.get("split") == split]
        self.processed_dir = processed_dir
        self.split = split
        self.target_size = target_size
        self.transform_mode = transform_mode
        self.augmentation = augmentation
        self.domain_technique = domain_technique
        self.use_lung_mask_crop = use_lung_mask_crop
        self.seed = seed

        sources = sorted({str(r.get("source", "unknown")) for r in self.rows})
        self.source_to_idx = {s: i for i, s in enumerate(sources)}
        _prewarm_dataset_cache(self.rows, processed_dir, target_size)
        self.style_bank: list[np.ndarray] = []
        if split == "train" and domain_technique == "style_rand":
            for r in self.rows[:64]:
                im = cv2.imread(
                    str(processed_dir / r["filename"]), cv2.IMREAD_GRAYSCALE
                )
                if im is not None:
                    self.style_bank.append(
                        resize_with_padding(im, target_size)
                    )

    def __len__(self) -> int:
        return len(self.rows)

    def _to_tensor_np(self, img: np.ndarray) -> np.ndarray:
        if self.transform_mode == "xrv_standard":
            return normalize_xrv(img)[None, :, :]
        if self.transform_mode == "imagenet_rgb":
            base = img.astype(np.float32) / 255.0
            rgb = np.stack([base, base, base], axis=0)
            mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
            std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
            return (rgb - mean) / std
        if self.transform_mode == "clip_rgb":
            base = img.astype(np.float32) / 255.0
            rgb = np.stack([base, base, base], axis=0)
            mean = np.array(CLIP_MEAN, dtype=np.float32)[:, None, None]
            std = np.array(CLIP_STD, dtype=np.float32)[:, None, None]
            return (rgb - mean) / std
        if self.transform_mode in {"otsu_oct15", "otsu_nov21", "lung_seg_v1"}:
            return apply_transform_mode(
                img, transform_mode=self.transform_mode, normalize=True
            )
        ch = normalize_xray(img)
        return np.stack([ch, ch, ch], axis=0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int, str]:
        row = self.rows[idx]
        img = _get_cached_resized_image(
            self.processed_dir / row["filename"], self.target_size
        ).copy()

        if self.domain_technique == "intensity_std":
            img = _apply_intensity_standardization(img)

        rng = np.random.default_rng(self.seed + idx)
        if self.split == "train" and self.domain_technique == "style_rand":
            img = _apply_style_rand(img, self.style_bank, rng)

        img = apply_augmentation_pipeline(
            img,
            augmentation_mode=self.augmentation,
            is_train=(self.split == "train"),
            rng=rng,
            use_lung_mask_crop=self.use_lung_mask_crop,
        )
        tensor_np = self._to_tensor_np(img)
        label_id = LABEL_TO_ID[row["label"]]
        src_id = self.source_to_idx.get(str(row.get("source", "")), 0)
        return (
            torch.from_numpy(tensor_np.astype(np.float32)),
            label_id,
            src_id,
            str(row["image_id"]),
        )


def _resolve_depth_flags(depth: str) -> tuple[bool, int]:
    if depth in {"frozen", "linear_probe"}:
        return True, 0
    if depth == "last2":
        return False, 2
    if depth == "last4":
        return False, 4
    return False, 99


def _resolve_tmode(cfg: ExperimentConfig) -> str:
    if cfg.transform_mode != "auto":
        return cfg.transform_mode
    lower = cfg.model_name.lower()
    if "xrv" in lower:
        return "xrv_standard"
    if "dinov2" in lower:
        return "otsu_nov21"
    if is_openclip_model(cfg.model_name):
        return "clip_rgb"
    return "imagenet_rgb"


def _make_sampler(
    ds: ManifestSplitDataset,
    *,
    source_balanced: bool,
) -> WeightedRandomSampler | None:
    if not source_balanced or len(ds) == 0:
        return None
    counts: dict[tuple[str, str], int] = {}
    for r in ds.rows:
        key = (str(r.get("source", "")), str(r.get("label", "")))
        counts[key] = counts.get(key, 0) + 1
    weights = [
        1.0 / counts[(str(r.get("source", "")), str(r.get("label", "")))]
        for r in ds.rows
    ]
    return WeightedRandomSampler(
        weights, num_samples=len(ds), replacement=True
    )


def _write_status(
    run_dir: Path,
    *,
    run_id: str,
    approach: str,
    state: str,
    epoch: int,
    epochs_total: int,
    val_auc: float,
    train_loss: float,
    eta_seconds: int,
    message: str,
) -> None:
    gpu_mem = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    payload = {
        "run_id": run_id,
        "approach": approach,
        "state": state,
        "epoch": epoch,
        "epochs_total": epochs_total,
        "val_auc": round(val_auc, 6),
        "train_loss": round(train_loss, 6),
        "eta_seconds": eta_seconds,
        "gpu_mem_mb": round(gpu_mem, 1),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "message": message,
    }
    (run_dir / "status.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def _write_env_and_config(
    run_dir: Path,
    cfg: ExperimentConfig,
    split_ref: dict[str, Any],
) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        sha = "unknown"
    env_payload = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": sha,
    }
    (run_dir / "env.json").write_text(
        json.dumps(env_payload, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "split_ref.json").write_text(
        json.dumps(split_ref, indent=2) + "\n", encoding="utf-8"
    )
    cfg_text = json.dumps(
        {
            "run_id": cfg.run_id,
            "approach": cfg.approach,
            "model_name": cfg.model_name,
            "transform_mode": cfg.transform_mode,
            "augmentation": cfg.augmentation,
            "finetune_depth": cfg.finetune_depth,
            "loss_type": cfg.loss_type,
            "domain_technique": cfg.domain_technique,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "learning_rate": cfg.learning_rate,
            "backbone_lr": cfg.backbone_lr,
            "seed": cfg.seed,
        },
        indent=2,
    )
    (run_dir / "config.resolved.toml").write_text(
        f"# Resolved experiment config\n{cfg_text}\n", encoding="utf-8"
    )
    return hashlib.sha256(cfg_text.encode("utf-8")).hexdigest()[:16]


def _predict_dataset(
    model: nn.Module,
    ds: ManifestSplitDataset,
    *,
    batch_size: int,
    device: torch.device,
    use_tta: bool,
    seed: int,
) -> list[dict[str, Any]]:
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=0
    )
    model.eval()
    row_by_id = {str(r["image_id"]): r for r in ds.rows}
    out_rows: list[dict[str, Any]] = []
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for imgs, labels, _src_ids, img_ids in loader:
            imgs_d = imgs.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(pixel_values=imgs_d).logits
                probs = torch.softmax(logits, dim=1)[:, 1]
                if use_tta:
                    flipped = torch.flip(imgs_d, dims=[3])
                    p_flip = torch.softmax(
                        model(pixel_values=flipped).logits, dim=1
                    )[:, 1]
                    probs = 0.5 * (probs + p_flip)
            probs_np = probs.float().cpu().numpy()
            lbl_np = labels.numpy()
            for iid, p, y in zip(img_ids, probs_np, lbl_np):
                meta_row = row_by_id[str(iid)]
                out_rows.append(
                    {
                        "image_id": str(iid),
                        "source": str(meta_row["source"]),
                        "patient_id": anonymize_patient_id(
                            str(meta_row["patient_id"])
                        ),
                        "split": ds.split,
                        "label": int(y),
                        "prob_raw": f"{float(p):.8f}",
                        "prob_calibrated": f"{float(p):.8f}",
                        "fold_or_seed": seed,
                    }
                )
    return out_rows


def _generate_sample_gradcam(
    model: nn.Module,
    ds: ManifestSplitDataset,
    run_dir: Path,
    device: torch.device,
    errors_json: dict[str, Any],
) -> None:
    grad_dir = run_dir / "gradcam"
    grad_dir.mkdir(parents=True, exist_ok=True)
    targets = (
        errors_json.get("top_false_negatives", [])[:3]
        + errors_json.get("top_false_positives", [])[:3]
    )
    row_by_id = {str(r["image_id"]): i for i, r in enumerate(ds.rows)}
    for item in targets:
        iid = str(item["image_id"])
        if iid not in row_by_id:
            continue
        idx = row_by_id[iid]
        tensor, _, _, _ = ds[idx]
        try:
            cam_res = generate_cam_overlay(
                model, tensor.unsqueeze(0).to(device), target_class=1
            )
            cv2.imwrite(
                str(grad_dir / f"{iid}_cam.png"),
                cv2.cvtColor(cam_res.overlay, cv2.COLOR_RGB2BGR),
            )
        except Exception as exc:
            LOGGER.debug("Grad-CAM skipped for %s: %s", iid, exc)


def _adapt_bn_on_unlabeled_test(
    model: nn.Module,
    test_ds: ManifestSplitDataset,
    batch_size: int,
    device: torch.device,
) -> None:
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.train()
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0
    )
    with torch.no_grad():
        for imgs, _, _, _ in loader:
            _ = model(pixel_values=imgs.to(device))
    model.eval()


def _build_datasets_and_loaders(
    cfg: ExperimentConfig,
    manifest_rows: list[dict[str, str]],
    processed_dir: Path,
    device: torch.device,
) -> tuple[
    ManifestSplitDataset,
    ManifestSplitDataset,
    ManifestSplitDataset,
    DataLoader[Any],
    DataLoader[Any],
]:
    target_size = cfg.target_size or get_default_target_size(cfg.model_name)
    tmode = _resolve_tmode(cfg)
    eval_aug = "clahe" if "clahe" in cfg.augmentation else "none"

    train_ds = ManifestSplitDataset(
        manifest_rows,
        processed_dir,
        split="train",
        target_size=target_size,
        transform_mode=tmode,
        augmentation=cfg.augmentation,
        domain_technique=cfg.domain_technique,
        use_lung_mask_crop=cfg.use_lung_mask_crop,
        seed=cfg.seed,
    )
    if cfg.max_train_samples and len(train_ds) > cfg.max_train_samples:
        train_ds.rows = train_ds.rows[: cfg.max_train_samples]
    val_ds = ManifestSplitDataset(
        manifest_rows,
        processed_dir,
        split="val",
        target_size=target_size,
        transform_mode=tmode,
        augmentation=eval_aug,
        domain_technique=cfg.domain_technique,
        use_lung_mask_crop=cfg.use_lung_mask_crop,
        seed=cfg.seed,
    )
    test_ds = ManifestSplitDataset(
        manifest_rows,
        processed_dir,
        split="test",
        target_size=target_size,
        transform_mode=tmode,
        augmentation=eval_aug,
        domain_technique=cfg.domain_technique,
        use_lung_mask_crop=cfg.use_lung_mask_crop,
        seed=cfg.seed,
    )
    sampler = _make_sampler(
        train_ds, source_balanced=cfg.source_balanced_sampling
    )
    heavy_cpu = tmode in {"otsu_oct15", "otsu_nov21", "lung_seg_v1"}
    if heavy_cpu:
        nw = max(0, min(4, int(cfg.num_workers)))
    elif len(manifest_rows) <= 8500:
        nw = 0
    else:
        nw = max(0, int(cfg.num_workers))
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=nw,
        persistent_workers=(nw > 0),
        worker_init_fn=seed_worker,
        generator=make_generator(cfg.seed),
        pin_memory=(device.type == "cuda"),
    )
    vnw = 0 if nw == 0 else min(2, nw)
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=vnw,
        persistent_workers=(vnw > 0),
        pin_memory=(device.type == "cuda"),
    )
    return train_ds, val_ds, test_ds, train_loader, val_loader


def _build_loss_fn(
    cfg: ExperimentConfig,
    train_ds: ManifestSplitDataset,
    device: torch.device,
) -> nn.Module:
    if cfg.loss_type == "focal":
        return FocalLoss(gamma=2.0)
    if cfg.loss_type == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    n_pos = sum(1 for r in train_ds.rows if r["label"] == "TB")
    n_neg = max(1, len(train_ds.rows) - n_pos)
    w = torch.tensor([1.0, n_neg / max(1, n_pos)], device=device)
    return nn.CrossEntropyLoss(weight=w)


def _init_domain_helpers(
    cfg: ExperimentConfig,
    model: nn.Module,
    train_ds: ManifestSplitDataset,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[DANNHelper | None, GroupDROState | None]:
    n_domains = max(1, len(train_ds.source_to_idx))
    dann: DANNHelper | None = None
    group_dro: GroupDROState | None = None
    if cfg.domain_technique == "dann" and n_domains > 1:
        dann = DANNHelper(model, n_domains, device)
        if dann.enabled:
            optimizer.add_param_group(
                {
                    "params": list(dann.head.parameters()),
                    "lr": cfg.learning_rate,
                }
            )
    elif cfg.domain_technique == "group_dro" and n_domains > 1:
        group_dro = GroupDROState(n_domains, device)
    return dann, group_dro


def _train_epochs(
    cfg: ExperimentConfig,
    model: nn.Module,
    train_ds: ManifestSplitDataset,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    run_dir: Path,
    device: torch.device,
) -> float:
    freeze, top_k = _resolve_depth_flags(cfg.finetune_depth)
    tcfg = TrainConfig(
        learning_rate=cfg.learning_rate,
        backbone_lr=cfg.backbone_lr,
        layer_decay=cfg.layer_decay,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        freeze_backbone=freeze,
        train_top_k=top_k,
        epochs=cfg.epochs,
    )
    optimizer = _setup_optimizer(model, tcfg)
    dann, group_dro = _init_domain_helpers(
        cfg, model, train_ds, optimizer, device
    )
    scheduler = _setup_scheduler(optimizer, cfg.epochs, cfg.warmup_ratio)
    criterion = _build_loss_fn(cfg, train_ds, device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_auc = -1.0
    best_ckpt = run_dir / "checkpoints" / "best_model.pt"
    last_ckpt = run_dir / "checkpoints" / "last_checkpoint.pt"
    start_epoch = 0
    if last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"])
        best_auc = float(ckpt.get("best_auc", -1.0))

    no_imp = 0
    t0 = time.time()
    try:
        for epoch in range(start_epoch, cfg.epochs):
            model.train()
            running_loss = 0.0
            alpha_dann = float(epoch + 1) / max(1, cfg.epochs)
            for imgs, labels, sids, _iids in train_loader:
                lbl_d = labels.to(device)
                sid_d = sids.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast(
                    "cuda", enabled=(device.type == "cuda")
                ):
                    logits = model(pixel_values=imgs.to(device)).logits
                    if group_dro is not None:
                        loss = group_dro.loss(logits, lbl_d, sid_d)
                    else:
                        loss = criterion(logits, lbl_d)
                    if dann is not None and dann.enabled:
                        loss = loss + dann.domain_loss(sid_d, alpha=alpha_dann)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * len(lbl_d)
            scheduler.step()
            tr_loss = running_loss / max(1, len(train_ds))

            val_auc = _eval_val_auc(model, val_loader, device)
            if val_auc > best_auc + 1e-4:
                best_auc = val_auc
                no_imp = 0
                torch.save({"model_state_dict": model.state_dict()}, best_ckpt)
            else:
                no_imp += 1

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_auc": best_auc,
                },
                last_ckpt,
            )
            _append_log_and_status(
                run_dir,
                cfg,
                epoch + 1,
                tr_loss,
                val_auc,
                time.time() - t0,
                start_epoch,
            )
            if no_imp >= cfg.patience:
                break
    finally:
        if dann is not None:
            dann.close()

    if best_ckpt.is_file():
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    return best_auc


def _eval_val_auc(
    model: nn.Module,
    val_loader: DataLoader[Any],
    device: torch.device,
) -> float:
    model.eval()
    v_probs: list[float] = []
    v_labels: list[int] = []
    with torch.no_grad():
        for imgs, labels, _sids, _iids in val_loader:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(pixel_values=imgs.to(device)).logits
                probs = torch.softmax(logits, dim=1)[:, 1]
            v_probs.extend(probs.float().cpu().numpy().tolist())
            v_labels.extend(labels.numpy().tolist())
    if len(set(v_labels)) <= 1:
        return 0.5
    return float(roc_auc_score(v_labels, v_probs))


def _append_log_and_status(
    run_dir: Path,
    cfg: ExperimentConfig,
    epoch_num: int,
    tr_loss: float,
    val_auc: float,
    elapsed: float,
    start_epoch: int,
) -> None:
    with (run_dir / "logs" / "train.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(
            json.dumps(
                {
                    "epoch": epoch_num,
                    "train_loss": round(tr_loss, 6),
                    "val_auc": round(val_auc, 6),
                }
            )
            + "\n"
        )
    done = max(1, epoch_num - start_epoch)
    eta = int((elapsed / done) * max(0, cfg.epochs - epoch_num))
    _write_status(
        run_dir,
        run_id=cfg.run_id,
        approach=cfg.approach,
        state="running",
        epoch=epoch_num,
        epochs_total=cfg.epochs,
        val_auc=val_auc,
        train_loss=tr_loss,
        eta_seconds=eta,
        message=f"Epoch {epoch_num}/{cfg.epochs} complete",
    )


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """Execute one complete config-driven training + evaluation run."""
    val_res = validate_split_ref(cfg.split_ref_path)
    if not val_res.is_valid:
        raise RuntimeError(
            f"Leakage check failed before run {cfg.run_id}: {val_res.errors}"
        )

    split_ref = json.loads(cfg.split_ref_path.read_text(encoding="utf-8"))
    processed_dir = Path(split_ref["processed_dir"])
    with Path(split_ref["manifest_path"]).open(
        "r", encoding="utf-8"
    ) as handle:
        manifest_rows = list(csv.DictReader(handle))

    run_dir = ensure_run_dir(cfg.results_root, cfg.approach, cfg.run_id)
    cfg_hash = _write_env_and_config(run_dir, cfg, split_ref)

    set_deterministic_seed(cfg.seed, deterministic=False)
    device = get_device("auto")
    freeze, top_k = _resolve_depth_flags(cfg.finetune_depth)

    train_ds, val_ds, test_ds, train_loader, val_loader = (
        _build_datasets_and_loaders(cfg, manifest_rows, processed_dir, device)
    )
    model = build_model(
        model_name=cfg.model_name,
        num_labels=2,
        freeze_backbone=freeze,
        train_top_k=top_k,
    ).to(device)

    best_auc = _train_epochs(
        cfg, model, train_ds, train_loader, val_loader, run_dir, device
    )
    if cfg.domain_technique == "bn_adapt":
        _adapt_bn_on_unlabeled_test(model, test_ds, cfg.batch_size, device)

    all_pred_rows = _predict_dataset(
        model,
        val_ds,
        batch_size=cfg.batch_size,
        device=device,
        use_tta=cfg.use_tta,
        seed=cfg.seed,
    ) + _predict_dataset(
        model,
        test_ds,
        batch_size=cfg.batch_size,
        device=device,
        use_tta=cfg.use_tta,
        seed=cfg.seed,
    )
    with (run_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(PREDICTIONS_CSV_COLUMNS)
        )
        writer.writeheader()
        writer.writerows(all_pred_rows)

    cmd_str = (
        f"tb train --config {cfg.source_config_path}"
        if cfg.source_config_path
        else f"tb train --config configs/{cfg.run_id}.toml"
    )
    meta = RunMetadata(
        run_id=cfg.run_id,
        approach=cfg.approach,
        model=cfg.model_name,
        pretraining=cfg.pretraining,
        augmentation=cfg.augmentation,
        finetune_depth=cfg.finetune_depth,
        scheme=str(split_ref["scheme"]),
        split_hash=str(split_ref["split_hash"]),
        seed=cfg.seed,
        train_sources=tuple(sorted({str(r["source"]) for r in train_ds.rows})),
        test_sources=tuple(sorted({str(r["source"]) for r in test_ds.rows})),
        config_hash=cfg_hash,
        command=cmd_str,
        contaminated_sources=cfg.contaminated_sources,
        reproduction_status=cfg.reproduction_status,
        n_bootstrap=cfg.n_bootstrap,
    )
    metrics = evaluate_run(run_dir, meta)
    err_json = json.loads(
        (run_dir / "errors.json").read_text(encoding="utf-8")
    )
    _generate_sample_gradcam(model, test_ds, run_dir, device, err_json)
    _write_status(
        run_dir,
        run_id=cfg.run_id,
        approach=cfg.approach,
        state="complete",
        epoch=cfg.epochs,
        epochs_total=cfg.epochs,
        val_auc=best_auc,
        train_loss=0.0,
        eta_seconds=0,
        message="Run complete",
    )
    return metrics
