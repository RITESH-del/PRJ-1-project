"""Config generator and cross-site matrix summary for Approach 2 (LOSO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tb_detection.approaches.a1_pooled.suite import write_experiment_toml

LOSO_ROTATIONS: tuple[tuple[str, str], ...] = (
    ("shenzhen", "data/v2/splits/loso_shenzhen_s42/split_ref.json"),
    ("montgomery", "data/v2/splits/loso_montgomery_s42/split_ref.json"),
    ("nih", "data/v2/splits/loso_nih_s42/split_ref.json"),
)

LOSO_BACKBONES: tuple[tuple[str, str, str, int, str], ...] = (
    ("dinov2s", "facebook/dinov2-small", "selfsup", 518, "last4"),
    ("xrv_dn121", "xrv/densenet121-res224-all", "cxr_xrv", 224, "full"),
    ("convnextt", "convnext_tiny.in12k_ft_in1k", "imagenet", 224, "full"),
)

# Section 7 technique labels -> (augmentation, domain_technique, depth_ovr)
LOSO_TECHNIQUES: tuple[tuple[str, str, str, str | None], ...] = (
    ("baseline", "none", "baseline", None),
    ("clahe_scanner", "clahe_scanner", "baseline", None),
    ("intensity_std", "none", "intensity_std", None),
    ("dann", "clahe", "dann", None),
    ("group_dro", "clahe", "group_dro", None),
    ("style_rand", "none", "style_rand", None),
    ("bn_adapt", "none", "bn_adapt", None),
    ("linear_probe", "clahe", "linear_probe", "frozen"),
)


def generate_a2_configs(config_dir: Path) -> list[Path]:
    """Generate Approach 2 LOSO rotation and technique configs."""
    written: list[Path] = []
    for rot_name, split_path in LOSO_ROTATIONS:
        for b_tag, model_name, pretrain, size, depth in LOSO_BACKBONES:
            # Strongest 2 backbones (xrv_dn121 & dinov2s) run all 8 techs;
            # convnextt runs plain baseline reference
            techs = (
                LOSO_TECHNIQUES
                if b_tag in {"dinov2s", "xrv_dn121"}
                else LOSO_TECHNIQUES[:1]
            )
            for t_name, aug, dom_tech, depth_ovr in techs:
                # bn_adapt only applies to BatchNorm CNNs (XRV DenseNet121)
                if t_name == "bn_adapt" and b_tag != "xrv_dn121":
                    continue
                rid = f"a2_{rot_name}_{b_tag}_{t_name}_s42"
                payload: dict[str, Any] = {
                    "run_id": rid,
                    "approach": "a2_loso",
                    "split_ref_path": split_path,
                    "results_root": "results",
                    "model_name": model_name,
                    "pretraining": pretrain,
                    "transform_mode": "auto",
                    "augmentation": aug,
                    "finetune_depth": depth_ovr or depth,
                    "loss_type": "ce_weighted",
                    "source_balanced_sampling": True,
                    "domain_technique": dom_tech,
                    "use_lung_mask_crop": False,
                    "use_tta": False,
                    "epochs": 4,
                    "batch_size": 32 if size == 518 else 64,
                    "learning_rate": 3e-4,
                    "backbone_lr": 3e-5 if size == 518 else 5e-5,
                    "layer_decay": 0.75,
                    "warmup_ratio": 0.05,
                    "weight_decay": 0.05,
                    "label_smoothing": 0.05,
                    "patience": 3,
                    "target_size": [size, size],
                    "num_workers": 4,
                    "seed": 42,
                    "n_bootstrap": 300,
                }
                written.append(
                    write_experiment_toml(config_dir / f"{rid}.toml", payload)
                )
    return written


def _extract_row_metrics(m: dict[str, Any]) -> dict[str, Any]:
    cal = m.get("calibration", {})
    thr_info = m.get("threshold", {})
    overall = m["overall"]
    return {
        "run_id": m["run_id"],
        "model": m["model"],
        "test_sources": m.get("test_sources", []),
        "accuracy": overall["accuracy"]["value"],
        "accuracy_ci": overall["accuracy"].get("ci95"),
        "roc_auc": overall["roc_auc"]["value"],
        "roc_auc_ci": overall["roc_auc"].get("ci95"),
        "ece_before": cal.get("ece_before"),
        "ece_after": cal.get("ece_after"),
        "threshold_val": thr_info.get("youden"),
        "threshold_drift": m.get("threshold_drift"),
    }


def build_a2_summary(results_root: Path) -> dict[str, Any]:
    """Build source-by-technique matrix and worst-source headline summary."""
    a2_dir = results_root / "a2_loso"
    matrix: dict[str, list[dict[str, Any]]] = {
        "shenzhen": [],
        "montgomery": [],
        "nih": [],
    }
    if a2_dir.is_dir():
        for mpath in sorted(a2_dir.glob("*/metrics.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            ts = [s.lower() for s in data.get("test_sources", [])]
            for rot in matrix:
                if any(rot in s for s in ts):
                    matrix[rot].append(_extract_row_metrics(data))

    by_combo: dict[str, dict[str, float]] = {}
    for rot, rows in matrix.items():
        for r in rows:
            parts = str(r["run_id"]).split("_")
            combo = "_".join(parts[2:-1]) if len(parts) >= 4 else r["run_id"]
            by_combo.setdefault(combo, {})[rot] = float(r["accuracy"])

    combo_summary: dict[str, Any] = {}
    for combo, scores in by_combo.items():
        vals = list(scores.values())
        combo_summary[combo] = {
            "rotations": scores,
            "worst_source_acc": round(min(vals), 4) if vals else 0.0,
            "mean_acc": round(sum(vals) / len(vals), 4) if vals else 0.0,
        }

    ranked = sorted(
        combo_summary.items(),
        key=lambda kv: kv[1]["worst_source_acc"],
        reverse=True,
    )
    summary = {
        "matrix": matrix,
        "technique_summary": dict(ranked),
        "best_worst_source_combo": ranked[0][0] if ranked else None,
        "best_worst_source_acc": (
            ranked[0][1]["worst_source_acc"] if ranked else None
        ),
        "private_rotation_status": "not_applicable_no_private_dataset",
    }
    a2_dir.mkdir(parents=True, exist_ok=True)
    (a2_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
