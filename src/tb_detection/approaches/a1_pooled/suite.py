"""Config generator, Optuna validation HPO, and summary for Approach 1."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import optuna
import torch

from tb_detection.core.data.validate import validate_split_ref
from tb_detection.core.models.registry import build_model
from tb_detection.core.train.approach_runner import (
    ExperimentConfig,
    _build_datasets_and_loaders,
    _build_loss_fn,
    _eval_val_auc,
    _resolve_depth_flags,
)
from tb_detection.core.train.seeding import set_deterministic_seed
from tb_detection.core.train.trainer import (
    TrainConfig,
    _setup_optimizer,
    _setup_scheduler,
    get_device,
)


@dataclass(frozen=True)
class ModelSpec:
    """Backbone entry in the Approach 1 benchmark grid (1a-1f)."""

    key: str
    model_name: str
    pretraining: str
    input_size: int
    default_depth: str
    batch_size: int
    learning_rate: float
    backbone_lr: float


A1_MODEL_GRID: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="1a_xrv_densenet121",
        model_name="xrv/densenet121-res224-all",
        pretraining="cxr_xrv",
        input_size=224,
        default_depth="full",
        batch_size=64,
        learning_rate=3e-4,
        backbone_lr=5e-5,
    ),
    ModelSpec(
        key="1b_dinov2_small",
        model_name="facebook/dinov2-small",
        pretraining="selfsup",
        input_size=518,
        default_depth="last4",
        batch_size=32,
        learning_rate=3e-4,
        backbone_lr=3e-5,
    ),
    ModelSpec(
        key="1c_dinov2_base",
        model_name="facebook/dinov2-base",
        pretraining="selfsup",
        input_size=518,
        default_depth="last2",
        batch_size=24,
        learning_rate=2e-4,
        backbone_lr=2e-5,
    ),
    ModelSpec(
        key="1d_convnext_tiny",
        model_name="convnext_tiny.in12k_ft_in1k",
        pretraining="imagenet",
        input_size=224,
        default_depth="full",
        batch_size=64,
        learning_rate=3e-4,
        backbone_lr=5e-5,
    ),
    ModelSpec(
        key="1e_convnext_small",
        model_name="convnext_small",
        pretraining="imagenet",
        input_size=384,
        default_depth="full",
        batch_size=32,
        learning_rate=2e-4,
        backbone_lr=3e-5,
    ),
    ModelSpec(
        key="1f_swin_tiny",
        model_name="swin_tiny_patch4_window7_224",
        pretraining="imagenet",
        input_size=224,
        default_depth="full",
        batch_size=64,
        learning_rate=3e-4,
        backbone_lr=5e-5,
    ),
)

_SPEC_BY_KEY = {spec.key: spec for spec in A1_MODEL_GRID}


def write_experiment_toml(out_path: Path, payload: dict[str, Any]) -> Path:
    """Serialize an ``[experiment]`` TOML config deterministically."""
    lines = ["[experiment]"]
    for key, val in payload.items():
        if isinstance(val, bool):
            lines.append(f"{key} = {'true' if val else 'false'}")
        elif isinstance(val, int):
            lines.append(f"{key} = {val}")
        elif isinstance(val, float):
            lines.append(f"{key} = {val}")
        elif isinstance(val, list):
            items = ", ".join(
                json.dumps(x) if isinstance(x, str) else str(x) for x in val
            )
            lines.append(f"{key} = [{items}]")
        else:
            lines.append(f"{key} = {json.dumps(str(val))}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _base_payload(
    spec: ModelSpec,
    *,
    run_id: str,
    seed: int = 42,
    depth: str | None = None,
    loss_type: str = "ce_weighted",
    augmentation: str = "clahe",
    use_tta: bool = False,
    epochs: int = 10,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "approach": "a1_pooled",
        "split_ref_path": f"data/v2/splits/pooled_s{seed}/split_ref.json",
        "results_root": "results",
        "model_name": spec.model_name,
        "pretraining": spec.pretraining,
        "transform_mode": "auto",
        "augmentation": augmentation,
        "finetune_depth": depth or spec.default_depth,
        "loss_type": loss_type,
        "source_balanced_sampling": True,
        "domain_technique": "baseline",
        "use_lung_mask_crop": False,
        "use_tta": use_tta,
        "epochs": epochs,
        "batch_size": spec.batch_size,
        "learning_rate": spec.learning_rate,
        "backbone_lr": spec.backbone_lr,
        "layer_decay": 0.75,
        "warmup_ratio": 0.05,
        "weight_decay": 0.05,
        "label_smoothing": 0.05,
        "patience": min(5, max(3, epochs - 2)),
        "target_size": [spec.input_size, spec.input_size],
        "num_workers": 4,
        "seed": seed,
        "n_bootstrap": 300,
    }


def generate_a1_configs(config_dir: Path) -> list[Path]:
    """Generate Approach 1 baseline, ablation, TTA, and 5-seed TOMLs."""
    written: list[Path] = []
    for spec in A1_MODEL_GRID:
        p = _base_payload(spec, run_id=f"a1_{spec.key}_s42", seed=42)
        written.append(
            write_experiment_toml(config_dir / f"{p['run_id']}.toml", p)
        )

    ablation_specs = (
        _SPEC_BY_KEY["1b_dinov2_small"],
        _SPEC_BY_KEY["1d_convnext_tiny"],
    )
    for spec in ablation_specs:
        tag = spec.key.split("_", 1)[1]
        for depth in ("frozen", "last2", "last4", "full"):
            rid = f"a1_{tag}_depth_{depth}_s42"
            p = _base_payload(spec, run_id=rid, depth=depth, epochs=4)
            written.append(
                write_experiment_toml(config_dir / f"{rid}.toml", p)
            )
        for loss_t in ("ce_weighted", "focal", "label_smoothing"):
            rid = f"a1_{tag}_loss_{loss_t}_s42"
            p = _base_payload(spec, run_id=rid, loss_type=loss_t, epochs=4)
            written.append(
                write_experiment_toml(config_dir / f"{rid}.toml", p)
            )
        for aug in ("none", "clahe", "scanner", "clahe_scanner"):
            rid = f"a1_{tag}_aug_{aug}_s42"
            p = _base_payload(spec, run_id=rid, augmentation=aug, epochs=4)
            written.append(
                write_experiment_toml(config_dir / f"{rid}.toml", p)
            )

    seed_specs = (
        _SPEC_BY_KEY["1b_dinov2_small"],
        _SPEC_BY_KEY["1d_convnext_tiny"],
        _SPEC_BY_KEY["1a_xrv_densenet121"],
    )
    for spec in seed_specs:
        tag = spec.key.split("_", 1)[1]
        for seed in range(42, 47):
            rid = f"a1_{tag}_best_s{seed}"
            p = _base_payload(
                spec, run_id=rid, seed=seed, use_tta=False, epochs=7
            )
            written.append(
                write_experiment_toml(config_dir / f"{rid}.toml", p)
            )
        rid_tta = f"a1_{tag}_best_tta_s42"
        p_tta = _base_payload(
            spec, run_id=rid_tta, seed=42, use_tta=True, epochs=7
        )
        written.append(
            write_experiment_toml(config_dir / f"{rid_tta}.toml", p_tta)
        )
    return written


def _run_optuna_trial(
    base_cfg: ExperimentConfig,
    manifest_rows: list[dict[str, str]],
    processed_dir: Path,
    trial: optuna.Trial,
    max_epochs: int,
) -> float:
    device = get_device("auto")
    set_deterministic_seed(base_cfg.seed, deterministic=False)
    lr = trial.suggest_float("learning_rate", 5e-5, 8e-4, log=True)
    backbone_lr = lr * trial.suggest_float("backbone_ratio", 0.05, 0.25)
    weight_decay = trial.suggest_float("weight_decay", 0.01, 0.08)
    aug = trial.suggest_categorical(
        "augmentation", ["none", "clahe", "clahe_scanner"]
    )

    trial_cfg = ExperimentConfig(
        run_id=f"{base_cfg.run_id}_t{trial.number}",
        approach=base_cfg.approach,
        split_ref_path=base_cfg.split_ref_path,
        results_root=base_cfg.results_root,
        model_name=base_cfg.model_name,
        pretraining=base_cfg.pretraining,
        augmentation=str(aug),
        finetune_depth=base_cfg.finetune_depth,
        epochs=max_epochs,
        batch_size=base_cfg.batch_size,
        learning_rate=float(lr),
        backbone_lr=float(backbone_lr),
        weight_decay=float(weight_decay),
        target_size=base_cfg.target_size,
        seed=base_cfg.seed,
        max_train_samples=base_cfg.max_train_samples,
    )
    train_ds, _, _, train_loader, val_loader = _build_datasets_and_loaders(
        trial_cfg, manifest_rows, processed_dir, device
    )
    freeze, top_k = _resolve_depth_flags(trial_cfg.finetune_depth)
    model = build_model(
        trial_cfg.model_name,
        num_labels=2,
        freeze_backbone=freeze,
        train_top_k=top_k,
    ).to(device)
    tcfg = TrainConfig(
        learning_rate=trial_cfg.learning_rate,
        backbone_lr=trial_cfg.backbone_lr,
        layer_decay=trial_cfg.layer_decay,
        weight_decay=trial_cfg.weight_decay,
        freeze_backbone=freeze,
        train_top_k=top_k,
        epochs=max_epochs,
    )
    opt = _setup_optimizer(model, tcfg)
    sched = _setup_scheduler(opt, max_epochs, trial_cfg.warmup_ratio)
    crit = _build_loss_fn(trial_cfg, train_ds, device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_auc = 0.0
    for ep in range(max_epochs):
        model.train()
        for imgs, labels, _sids, _iids in train_loader:
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = crit(
                    model(pixel_values=imgs.to(device)).logits,
                    labels.to(device),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        val_auc = _eval_val_auc(model, val_loader, device)
        best_auc = max(best_auc, val_auc)
        trial.report(val_auc, step=ep)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return best_auc


def run_a1_optuna(
    cfg_path: Path,
    *,
    n_trials: int = 20,
    max_epochs: int = 3,
    max_train_samples: int | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run validation-only Optuna search with <= 30% epoch budget + pruning."""
    cfg = ExperimentConfig.from_toml(cfg_path)
    if max_train_samples is not None:
        cfg.max_train_samples = max_train_samples
    val_res = validate_split_ref(cfg.split_ref_path)
    if not val_res.is_valid:
        raise RuntimeError(f"Split invalid: {val_res.errors}")
    split_ref = json.loads(cfg.split_ref_path.read_text(encoding="utf-8"))
    with Path(split_ref["manifest_path"]).open("r", encoding="utf-8") as h:
        manifest_rows = list(csv.DictReader(h))
    processed_dir = Path(split_ref["processed_dir"])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=1
        ),
    )
    study.optimize(
        lambda tr: _run_optuna_trial(
            cfg, manifest_rows, processed_dir, tr, max_epochs
        ),
        n_trials=n_trials,
    )
    payload = {
        "model_name": cfg.model_name,
        "n_trials": n_trials,
        "max_epochs_per_trial": max_epochs,
        "best_val_auc": float(study.best_value),
        "best_params": dict(study.best_params),
        "evaluation_split": "val_only",
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def build_a1_summary(results_root: Path) -> dict[str, Any]:
    """Aggregate Approach 1 ranked runs, 5-seed stats, and <90% flags."""
    a1_dir = results_root / "a1_pooled"
    runs: list[dict[str, Any]] = []
    if a1_dir.is_dir():
        for mpath in sorted(a1_dir.glob("*/metrics.json")):
            runs.append(json.loads(mpath.read_text(encoding="utf-8")))

    ranked = sorted(
        runs,
        key=lambda r: float(r["overall"]["roc_auc"]["value"]),
        reverse=True,
    )
    flagged: list[dict[str, Any]] = []
    seed_groups: dict[str, list[float]] = {}
    for run in ranked:
        rid = str(run["run_id"])
        acc = float(run["overall"]["accuracy"]["value"])
        src_flags = [
            src
            for src, sd in run.get("per_source", {}).items()
            if float(sd["accuracy"]["value"]) < 0.90
        ]
        if src_flags:
            flagged.append({"run_id": rid, "sources_below_90": src_flags})
        stem = rid.rsplit("_s", 1)[0] if "_s" in rid else rid
        seed_groups.setdefault(stem, []).append(acc)

    seed_stats = {
        stem: {
            "n_seeds": len(vals),
            "acc_mean": round(mean(vals), 4),
            "acc_std": round(stdev(vals), 4) if len(vals) > 1 else 0.0,
        }
        for stem, vals in seed_groups.items()
        if len(vals) >= 2
    }
    summary = {
        "n_runs": len(ranked),
        "best_run_id": ranked[0]["run_id"] if ranked else None,
        "best_accuracy": (
            ranked[0]["overall"]["accuracy"]["value"] if ranked else None
        ),
        "best_roc_auc": (
            ranked[0]["overall"]["roc_auc"]["value"] if ranked else None
        ),
        "seed_aggregates": seed_stats,
        "sources_below_90_flags": flagged,
    }
    a1_dir.mkdir(parents=True, exist_ok=True)
    (a1_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
