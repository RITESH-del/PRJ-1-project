"""Approach 4: Privileged demographic text alignment (image-only inference)."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from tb_detection.core.data.patient import anonymize_patient_id
from tb_detection.core.data.splits import build_split_file
from tb_detection.core.data.text_inventory import load_safe_metadata_lookup
from tb_detection.core.data.validate import validate_split_ref
from tb_detection.core.eval.biostatistics import compute_patient_bootstrap_ci
from tb_detection.core.eval.harness import RunMetadata, evaluate_run
from tb_detection.core.eval.metrics import PREDICTIONS_CSV_COLUMNS
from tb_detection.core.models.registry import build_model
from tb_detection.core.models.vlm import OpenCLIPClassifier
from tb_detection.core.tracking.registry import ensure_run_dir
from tb_detection.core.train.approach_runner import (
    ExperimentConfig,
    ManifestSplitDataset,
    _resolve_tmode,
)
from tb_detection.core.train.domain import find_classifier_linear
from tb_detection.core.train.seeding import (
    make_generator,
    seed_worker,
    set_deterministic_seed,
)
from tb_detection.core.train.trainer import (
    TrainConfig,
    _setup_optimizer,
    _setup_scheduler,
    get_device,
)

LEAKY_TOKENS: tuple[str, ...] = (
    "tb",
    "ptb",
    "stb",
    "mtb",
    "tuberculosis",
    "normal",
    "positive",
    "negative",
)
_LEAK_RE = re.compile(
    r"\b(?:" + "|".join(LEAKY_TOKENS) + r")\b", re.IGNORECASE
)


@dataclass
class PrivilegedConfig:
    """Configuration for one Approach 4 privileged-text or control run."""

    run_id: str
    split_ref_path: Path
    results_root: Path = Path("results")
    raw_dir: Path = Path("data/raw")
    image_model_name: str = "xrv/densenet121-res224-chex"
    text_model_name: str = "biomedclip"
    align_weight: float = 0.5
    field_subset: str = "age_sex"
    text_dropout: float = 0.0
    freeze_text: bool = True
    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 3e-4
    backbone_lr: float = 3e-5
    seed: int = 42
    n_bootstrap: int = 300
    target_size: tuple[int, int] = (224, 224)


def build_a4_subset_splits(
    manifest_parquet: Path,
    out_dir: Path,
    *,
    seed: int = 42,
) -> dict[str, Path]:
    """Build 800-scan Shenzhen + Montgomery covered-subset splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = ("shenzhen", "montgomery")
    paths: dict[str, Path] = {}
    for scheme in ("pooled", "loso_shenzhen", "loso_montgomery"):
        paths[scheme] = build_split_file(
            manifest_parquet,
            scheme=scheme,
            seed=seed,
            out_dir=out_dir,
            sources=sources,
        )
    return paths


def _normalize_sex(raw: str) -> str:
    clean = raw.strip().lower()
    if clean in {"m", "male"}:
        return "male"
    if clean in {"f", "female"}:
        return "female"
    return "unspecified sex"


def _normalize_age(raw: str) -> str:
    clean = re.sub(r"[^0-9]", "", raw.strip())
    return f"{int(clean)} year old" if clean else "adult"


def build_clinical_text(
    meta_entry: dict[str, str],
    *,
    field_subset: str = "age_sex",
) -> str:
    """Build strictly non-leaking demographic prompt from real CSV fields."""
    raw_joined = " ".join(str(v) for v in meta_entry.values())
    if _LEAK_RE.search(raw_joined):
        raise ValueError(
            f"Label-leaking token detected in metadata: {raw_joined}"
        )
    sex = _normalize_sex(meta_entry.get("sex", ""))
    age = _normalize_age(meta_entry.get("age", ""))
    if field_subset == "sex_only":
        text = f"Frontal chest radiograph of a {sex} patient."
    elif field_subset == "age_only":
        text = f"Frontal chest radiograph of an {age} patient."
    else:
        text = f"Frontal chest radiograph of a {age} {sex} patient."
    if _LEAK_RE.search(text):
        raise ValueError(f"Label-leaking token detected in prompt: {text}")
    return text


def _lookup_row_text(
    row: dict[str, str],
    lookup: dict[str, dict[str, str]],
    field_subset: str,
) -> str:
    stem = str(row["image_id"]).split("__", 1)[-1]
    entry = (
        lookup.get(stem)
        or lookup.get(f"{stem}.png")
        or lookup.get(stem.removesuffix(".png"))
    )
    if entry is None:
        return "Frontal chest radiograph examination."
    return build_clinical_text(entry, field_subset=field_subset)


def predict_image_only(
    model: nn.Module,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    """Run image-only inference with zero text inputs or text encoder."""
    model.eval()
    with torch.no_grad():
        logits: torch.Tensor = model(pixel_values=pixel_values).logits
        return torch.softmax(logits, dim=1)[:, 1]


def _encode_texts(
    text_vlm: OpenCLIPClassifier,
    prompts: list[str],
    device: torch.device,
    *,
    freeze_text: bool,
) -> torch.Tensor:
    tokens = text_vlm.tokenizer(prompts).to(device)
    enc_fn = getattr(text_vlm.clip_model, "encode_text")
    if freeze_text:
        with torch.no_grad():
            emb: torch.Tensor = enc_fn(tokens)
    else:
        emb = enc_fn(tokens)
    return F.normalize(emb.float(), dim=-1)


def _setup_a4_datasets(
    cfg: PrivilegedConfig,
    manifest_rows: list[dict[str, str]],
    processed_dir: Path,
) -> tuple[ManifestSplitDataset, ManifestSplitDataset, ManifestSplitDataset]:
    tmode = _resolve_tmode(
        ExperimentConfig(
            run_id=cfg.run_id,
            approach="a4_privileged",
            split_ref_path=cfg.split_ref_path,
            model_name=cfg.image_model_name,
        )
    )
    ds_args: dict[str, Any] = {
        "target_size": cfg.target_size,
        "transform_mode": tmode,
        "domain_technique": "baseline",
        "use_lung_mask_crop": False,
        "seed": cfg.seed,
    }
    tr = ManifestSplitDataset(
        manifest_rows,
        processed_dir,
        split="train",
        augmentation="clahe",
        **ds_args,
    )
    va = ManifestSplitDataset(
        manifest_rows,
        processed_dir,
        split="val",
        augmentation="none",
        **ds_args,
    )
    te = ManifestSplitDataset(
        manifest_rows,
        processed_dir,
        split="test",
        augmentation="none",
        **ds_args,
    )
    return tr, va, te


def _setup_alignment_branch(
    cfg: PrivilegedConfig,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    dev: torch.device,
) -> tuple[
    list[torch.Tensor],
    Any,
    nn.Linear | None,
    OpenCLIPClassifier | None,
]:
    captured: list[torch.Tensor] = []
    if cfg.align_weight <= 0.0:
        return captured, None, None, None
    clf = find_classifier_linear(model)
    if clf is None:
        raise RuntimeError("Classifier head missing for feature hook")
    text_vlm = OpenCLIPClassifier(
        cfg.text_model_name, freeze_backbone=cfg.freeze_text, train_top_k=0
    ).to(dev)
    if not cfg.freeze_text:
        for p in text_vlm.clip_model.parameters():
            p.requires_grad = True
        opt.add_param_group(
            {
                "params": list(text_vlm.clip_model.parameters()),
                "lr": cfg.backbone_lr,
            }
        )
    proj = nn.Linear(int(clf.in_features), text_vlm.embed_dim).to(dev)
    opt.add_param_group(
        {"params": list(proj.parameters()), "lr": cfg.learning_rate}
    )

    def _pre(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        if inp:
            captured.append(inp[0])

    handle = clf.register_forward_pre_hook(_pre)
    return captured, handle, proj, text_vlm


def _align_step_loss(
    cfg: PrivilegedConfig,
    feat: torch.Tensor,
    proj: nn.Linear,
    text_vlm: OpenCLIPClassifier,
    prompts: list[str],
    dev: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    img_emb = F.normalize(proj(feat.float()), dim=-1)
    txt_emb = _encode_texts(
        text_vlm, prompts, dev, freeze_text=cfg.freeze_text
    )
    keep = torch.tensor(
        rng.random(len(prompts)) >= cfg.text_dropout,
        device=dev,
        dtype=torch.float32,
    )
    if not torch.any(keep > 0):
        return feat.new_zeros(())
    cos = 1.0 - (img_emb * txt_emb).sum(dim=-1)
    return cfg.align_weight * ((cos * keep).sum() / keep.sum())


def _run_a4_train_loop(
    cfg: PrivilegedConfig,
    model: nn.Module,
    train_ds: ManifestSplitDataset,
    val_ds: ManifestSplitDataset,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    text_by_iid: dict[str, str],
    best_ckpt: Path,
    dev: torch.device,
) -> None:
    captured, handle, proj, text_vlm = _setup_alignment_branch(
        cfg, model, opt, dev
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=make_generator(cfg.seed),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0
    )
    n_pos = sum(1 for r in train_ds.rows if r["label"] == "TB")
    n_neg = max(1, len(train_ds.rows) - n_pos)
    ce_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, n_neg / max(1, n_pos)], device=dev)
    )
    best_auc = -1.0
    rng = np.random.default_rng(cfg.seed)
    try:
        for _ep in range(cfg.epochs):
            model.train()
            if text_vlm is not None and not cfg.freeze_text:
                text_vlm.train()
            for imgs, labels, _sids, iids in train_loader:
                captured.clear()
                opt.zero_grad()
                logits = model(pixel_values=imgs.to(dev)).logits
                loss = ce_fn(logits, labels.to(dev))
                if proj is not None and text_vlm is not None and captured:
                    prompts = [text_by_iid[str(iid)] for iid in iids]
                    loss = loss + _align_step_loss(
                        cfg, captured.pop(), proj, text_vlm, prompts, dev, rng
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            v_probs, v_lbls = [], []
            for v_imgs, v_y, _, _ in val_loader:
                v_probs.extend(
                    predict_image_only(model, v_imgs.to(dev))
                    .cpu()
                    .numpy()
                    .tolist()
                )
                v_lbls.extend(v_y.numpy().tolist())
            val_auc = (
                float(roc_auc_score(v_lbls, v_probs))
                if len(set(v_lbls)) > 1
                else 0.5
            )
            if val_auc > best_auc + 1e-4:
                best_auc = val_auc
                torch.save({"model_state_dict": model.state_dict()}, best_ckpt)
    finally:
        if handle is not None:
            handle.remove()


def run_privileged_experiment(cfg: PrivilegedConfig) -> dict[str, Any]:
    """Train image branch with optional text; evaluate image-only."""
    v_res = validate_split_ref(cfg.split_ref_path)
    if not v_res.is_valid:
        raise RuntimeError(
            f"Invalid split {cfg.split_ref_path}: {v_res.errors}"
        )

    split_ref = json.loads(cfg.split_ref_path.read_text(encoding="utf-8"))
    processed_dir = Path(split_ref["processed_dir"])
    with Path(split_ref["manifest_path"]).open("r", encoding="utf-8") as h:
        manifest_rows = list(csv.DictReader(h))

    lookup = load_safe_metadata_lookup(cfg.raw_dir)
    text_by_iid = {
        str(r["image_id"]): _lookup_row_text(r, lookup, cfg.field_subset)
        for r in manifest_rows
    }

    run_dir = ensure_run_dir(cfg.results_root, "a4_privileged", cfg.run_id)
    (run_dir / "split_ref.json").write_text(
        json.dumps(split_ref, indent=2) + "\n", encoding="utf-8"
    )
    set_deterministic_seed(cfg.seed, deterministic=False)
    dev = get_device("auto")
    train_ds, val_ds, test_ds = _setup_a4_datasets(
        cfg, manifest_rows, processed_dir
    )
    model = build_model(
        cfg.image_model_name,
        num_labels=2,
        freeze_backbone=False,
        train_top_k=4,
    ).to(dev)
    tcfg = TrainConfig(
        learning_rate=cfg.learning_rate,
        backbone_lr=cfg.backbone_lr,
        layer_decay=0.75,
        weight_decay=0.05,
        freeze_backbone=False,
        train_top_k=4,
        epochs=cfg.epochs,
    )
    opt = _setup_optimizer(model, tcfg)
    sched = _setup_scheduler(opt, cfg.epochs, 0.05)
    best_ckpt = run_dir / "checkpoints" / "image_only_checkpoint.pt"
    _run_a4_train_loop(
        cfg, model, train_ds, val_ds, opt, sched, text_by_iid, best_ckpt, dev
    )

    if best_ckpt.is_file():
        ckpt = torch.load(best_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    pred_rows: list[dict[str, Any]] = []
    for ds in (val_ds, test_ds):
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
        r_map = {str(r["image_id"]): r for r in ds.rows}
        for imgs, labels, _, iids in loader:
            probs_np = predict_image_only(model, imgs.to(dev)).cpu().numpy()
            for iid, p, y in zip(iids, probs_np, labels.numpy()):
                mr = r_map[str(iid)]
                pred_rows.append(
                    {
                        "image_id": str(iid),
                        "source": str(mr["source"]),
                        "patient_id": anonymize_patient_id(
                            str(mr["patient_id"])
                        ),
                        "split": ds.split,
                        "label": int(y),
                        "prob_raw": f"{float(p):.8f}",
                        "prob_calibrated": f"{float(p):.8f}",
                        "fold_or_seed": cfg.seed,
                    }
                )
    with (run_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle_csv:
        writer = csv.DictWriter(
            handle_csv, fieldnames=list(PREDICTIONS_CSV_COLUMNS)
        )
        writer.writeheader()
        writer.writerows(pred_rows)

    meta = RunMetadata(
        run_id=cfg.run_id,
        approach="a4_privileged",
        model=cfg.image_model_name,
        pretraining="cxr_chexpert",
        augmentation="clahe",
        finetune_depth=f"align_{cfg.align_weight}_{cfg.field_subset}",
        scheme=str(split_ref["scheme"]),
        split_hash=str(split_ref["split_hash"]),
        seed=cfg.seed,
        train_sources=tuple(sorted({str(r["source"]) for r in train_ds.rows})),
        test_sources=tuple(sorted({str(r["source"]) for r in test_ds.rows})),
        config_hash=f"a4_{cfg.align_weight}_{cfg.field_subset}",
        command=f"tb a4 --run-id {cfg.run_id}",
        n_bootstrap=cfg.n_bootstrap,
    )
    return evaluate_run(run_dir, meta)


def _paired_auc_delta(
    base_dir: Path, priv_dir: Path, *, seed: int = 42
) -> dict[str, Any]:
    with (base_dir / "predictions.csv").open("r", encoding="utf-8") as h:
        r0 = [r for r in csv.DictReader(h) if r["split"] == "test"]
    with (priv_dir / "predictions.csv").open("r", encoding="utf-8") as h:
        r1 = {
            r["image_id"]: r for r in csv.DictReader(h) if r["split"] == "test"
        }
    y = np.array([int(r["label"]) for r in r0], dtype=int)
    p0 = np.array([float(r["prob_calibrated"]) for r in r0], dtype=float)
    p1 = np.array(
        [float(r1[r["image_id"]]["prob_calibrated"]) for r in r0], dtype=float
    )
    pids = [str(r["patient_id"]) for r in r0]
    ci = compute_patient_bootstrap_ci(
        y,
        np.arange(len(y), dtype=float),
        pids,
        lambda yt, idx: (
            float(
                roc_auc_score(yt, p1[idx.astype(int)])
                - roc_auc_score(yt, p0[idx.astype(int)])
            )
            if len(set(yt)) > 1
            else 0.0
        ),
        n_bootstrap=300,
        seed=seed,
    )
    return {
        "auc_delta": round(float(ci.estimate), 4),
        "ci95": [round(float(ci.ci_lower), 4), round(float(ci.ci_upper), 4)],
        "significant": bool(ci.ci_lower > 0.0 or ci.ci_upper < 0.0),
    }


def build_a4_summary(results_root: Path) -> dict[str, Any]:
    """Summarize with-text vs without-text comparisons on covered subset."""
    a4_dir = results_root / "a4_privileged"
    runs: dict[str, dict[str, Any]] = {}
    if a4_dir.is_dir():
        for mp in sorted(a4_dir.glob("*/metrics.json")):
            data = json.loads(mp.read_text(encoding="utf-8"))
            runs[str(data["run_id"])] = data

    comparisons: list[dict[str, Any]] = []
    for sp in ("pooled", "loso_shenzhen", "loso_montgomery"):
        base_id = f"a4_{sp}_notext_s42"
        priv_id = f"a4_{sp}_text_w05_s42"
        if base_id in runs and priv_id in runs:
            delta = _paired_auc_delta(a4_dir / base_id, a4_dir / priv_id)
            comparisons.append(
                {
                    "split": sp,
                    "without_text_auc": runs[base_id]["overall"]["roc_auc"][
                        "value"
                    ],
                    "with_text_auc": runs[priv_id]["overall"]["roc_auc"][
                        "value"
                    ],
                    "without_text_acc": runs[base_id]["overall"]["accuracy"][
                        "value"
                    ],
                    "with_text_acc": runs[priv_id]["overall"]["accuracy"][
                        "value"
                    ],
                    **delta,
                }
            )

    summary = {
        "subset_size": 800,
        "covered_sources": ["shenzhen", "montgomery"],
        "excluded_sources": ["nih"],
        "n_runs": len(runs),
        "comparisons": comparisons,
    }
    a4_dir.mkdir(parents=True, exist_ok=True)
    (a4_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
