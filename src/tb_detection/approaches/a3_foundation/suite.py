"""Foundation-model verification, caching, zero-shot, probe, UMAP, configs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from torch.utils.data import DataLoader
from umap import UMAP

from tb_detection.approaches.a1_pooled.suite import write_experiment_toml
from tb_detection.core.data.patient import anonymize_patient_id
from tb_detection.core.data.validate import validate_split_ref
from tb_detection.core.eval.harness import RunMetadata, evaluate_run
from tb_detection.core.eval.metrics import PREDICTIONS_CSV_COLUMNS
from tb_detection.core.models.registry import LABEL_TO_ID, build_model
from tb_detection.core.models.vlm import OpenCLIPClassifier, is_openclip_model
from tb_detection.core.tracking.registry import ensure_run_dir
from tb_detection.core.train.approach_runner import (
    ExperimentConfig,
    ManifestSplitDataset,
    _resolve_tmode,
)
from tb_detection.core.train.domain import find_classifier_linear
from tb_detection.core.train.seeding import set_deterministic_seed
from tb_detection.core.train.trainer import get_device


@dataclass(frozen=True)
class FoundationSpec:
    """Verified foundation/control model specification for Approach 3."""

    tag: str
    model_name: str
    pretraining: str
    input_size: int
    is_vlm: bool
    contaminated_sources: tuple[str, ...]
    batch_size: int


A3_FOUNDATION_MODELS: tuple[FoundationSpec, ...] = (
    FoundationSpec(
        tag="xrv_all",
        model_name="xrv/densenet121-res224-all",
        pretraining="cxr_xrv_all",
        input_size=224,
        is_vlm=False,
        contaminated_sources=("nih",),
        batch_size=64,
    ),
    FoundationSpec(
        tag="xrv_chex",
        model_name="xrv/densenet121-res224-chex",
        pretraining="cxr_chexpert",
        input_size=224,
        is_vlm=False,
        contaminated_sources=(),
        batch_size=64,
    ),
    FoundationSpec(
        tag="xrv_pc",
        model_name="xrv/densenet121-res224-pc",
        pretraining="cxr_padchest",
        input_size=224,
        is_vlm=False,
        contaminated_sources=(),
        batch_size=64,
    ),
    FoundationSpec(
        tag="biomedclip",
        model_name="biomedclip",
        pretraining="biomed_vlm",
        input_size=224,
        is_vlm=True,
        contaminated_sources=(),
        batch_size=64,
    ),
    FoundationSpec(
        tag="dinov2s",
        model_name="facebook/dinov2-small",
        pretraining="selfsup_imagenet",
        input_size=518,
        is_vlm=False,
        contaminated_sources=(),
        batch_size=32,
    ),
    FoundationSpec(
        tag="clip_vitb32",
        model_name="clip",
        pretraining="general_vlm",
        input_size=224,
        is_vlm=True,
        contaminated_sources=(),
        batch_size=64,
    ),
)

A3_VLM_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "normal chest X-ray without active disease",
        "chest X-ray showing pulmonary tuberculosis",
    ),
    (
        "clear lungs with no pulmonary abnormality",
        "chest radiograph with tuberculosis infiltrates or cavitation",
    ),
    (
        "healthy thoracic radiograph, normal lung fields",
        "abnormal chest radiograph positive for tuberculosis",
    ),
    (
        "no evidence of infectious lung disease on chest X-ray",
        "apical consolidation and nodules consistent with tuberculosis",
    ),
    (
        "negative chest X-ray screening for tuberculosis",
        "positive chest X-ray screening for pulmonary tuberculosis",
    ),
)

_SPEC_BY_TAG = {s.tag: s for s in A3_FOUNDATION_MODELS}


def _extract_feature_batch(
    model: nn.Module,
    imgs: torch.Tensor,
    captured: list[torch.Tensor],
) -> torch.Tensor:
    if isinstance(model, OpenCLIPClassifier):
        return model.encode_image_features(imgs)
    _ = model(pixel_values=imgs)
    if not captured:
        raise RuntimeError("Failed to capture classifier pre-hook features")
    feat = captured.pop()
    if feat.ndim > 2:
        feat = feat.mean(dim=tuple(range(1, feat.ndim - 1)))
    return F.normalize(feat.float(), dim=-1)


def extract_manifest_embeddings(
    spec: FoundationSpec,
    split_ref_path: Path,
    cache_path: Path,
    *,
    seed: int = 42,
) -> Path:
    """Extract and cache L2-normalized image embeddings once per backbone."""
    if cache_path.is_file():
        return cache_path
    split_ref = json.loads(split_ref_path.read_text(encoding="utf-8"))
    processed_dir = Path(split_ref["processed_dir"])
    with Path(split_ref["manifest_path"]).open("r", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))

    dev = get_device("auto")
    set_deterministic_seed(seed, deterministic=False)
    model = build_model(
        spec.model_name, num_labels=2, freeze_backbone=True, train_top_k=0
    ).to(dev)
    model.eval()

    captured: list[torch.Tensor] = []
    handle: Any = None
    if not isinstance(model, OpenCLIPClassifier):
        clf = find_classifier_linear(model)
        if clf is not None:

            def _pre(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                if inp:
                    captured.append(inp[0].detach())

            handle = clf.register_forward_pre_hook(_pre)

    tmode = _resolve_tmode(
        ExperimentConfig(
            run_id="cache",
            approach="a3_foundation",
            split_ref_path=split_ref_path,
            model_name=spec.model_name,
        )
    )
    ds = ManifestSplitDataset(
        rows,
        processed_dir,
        split="all_rows_eval",
        target_size=(spec.input_size, spec.input_size),
        transform_mode=tmode,
        augmentation="none",
        domain_technique="baseline",
        use_lung_mask_crop=False,
        seed=seed,
    )
    # Bypass split filter by setting ds.rows directly in manifest order
    ds.rows = rows
    loader = DataLoader(
        ds, batch_size=spec.batch_size, shuffle=False, num_workers=0
    )
    embs: list[np.ndarray] = []
    try:
        with (
            torch.no_grad(),
            torch.amp.autocast("cuda", enabled=(dev.type == "cuda")),
        ):
            for imgs, _, _, _ in loader:
                feat = _extract_feature_batch(model, imgs.to(dev), captured)
                embs.append(feat.cpu().numpy().astype(np.float32))
    finally:
        if handle is not None:
            handle.remove()

    mat = np.concatenate(embs, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings=mat,
        image_id=np.array([str(r["image_id"]) for r in rows]),
        label=np.array(
            [LABEL_TO_ID[r["label"]] for r in rows], dtype=np.int64
        ),
        source=np.array([str(r["source"]) for r in rows]),
        patient_id=np.array([str(r["patient_id"]) for r in rows]),
    )
    return cache_path


def _align_split_indices(
    cache_ids: np.ndarray, split_ref_path: Path
) -> tuple[list[dict[str, str]], dict[str, list[int]]]:
    split_ref = json.loads(split_ref_path.read_text(encoding="utf-8"))
    with Path(split_ref["manifest_path"]).open("r", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    id_to_cache = {str(iid): i for i, iid in enumerate(cache_ids.tolist())}
    idx_by_split: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    rows_by_split: dict[str, list[dict[str, str]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for r in rows:
        sp = str(r.get("split", ""))
        iid = str(r["image_id"])
        if sp in idx_by_split and iid in id_to_cache:
            idx_by_split[sp].append(id_to_cache[iid])
            rows_by_split[sp].append(r)
    return rows_by_split["train"] + rows_by_split["val"] + rows_by_split[
        "test"
    ], {
        "train": idx_by_split["train"],
        "val": idx_by_split["val"],
        "test": idx_by_split["test"],
        "rows_train": rows_by_split["train"],  # type: ignore[dict-item]
        "rows_val": rows_by_split["val"],  # type: ignore[dict-item]
        "rows_test": rows_by_split["test"],  # type: ignore[dict-item]
    }


def _write_preds_and_eval(
    run_id: str,
    spec: FoundationSpec,
    depth_label: str,
    split_ref_path: Path,
    results_root: Path,
    val_rows: list[dict[str, str]],
    val_probs: np.ndarray,
    test_rows: list[dict[str, str]],
    test_probs: np.ndarray,
    train_sources: tuple[str, ...],
    *,
    seed: int = 42,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    split_ref = json.loads(split_ref_path.read_text(encoding="utf-8"))
    run_dir = ensure_run_dir(results_root, "a3_foundation", run_id)
    pred_rows: list[dict[str, Any]] = []
    for sp, rows_sp, probs_sp in (
        ("val", val_rows, val_probs),
        ("test", test_rows, test_probs),
    ):
        for r, p in zip(rows_sp, probs_sp.tolist()):
            pred_rows.append(
                {
                    "image_id": str(r["image_id"]),
                    "source": str(r["source"]),
                    "patient_id": anonymize_patient_id(str(r["patient_id"])),
                    "split": sp,
                    "label": LABEL_TO_ID[r["label"]],
                    "prob_raw": f"{float(p):.8f}",
                    "prob_calibrated": f"{float(p):.8f}",
                    "fold_or_seed": seed,
                }
            )
    with (run_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(PREDICTIONS_CSV_COLUMNS)
        )
        writer.writeheader()
        writer.writerows(pred_rows)

    (run_dir / "split_ref.json").write_text(
        json.dumps(split_ref, indent=2) + "\n", encoding="utf-8"
    )
    meta = RunMetadata(
        run_id=run_id,
        approach="a3_foundation",
        model=spec.model_name,
        pretraining=spec.pretraining,
        augmentation="none",
        finetune_depth=depth_label,
        scheme=str(split_ref["scheme"]),
        split_hash=str(split_ref["split_hash"]),
        seed=seed,
        train_sources=train_sources,
        test_sources=tuple(sorted({str(r["source"]) for r in test_rows})),
        config_hash=f"{spec.tag}_{depth_label}",
        command=f"tb embed --run-id {run_id}",
        contaminated_sources=spec.contaminated_sources,
        n_bootstrap=300,
    )
    metrics = evaluate_run(run_dir, meta)
    if extra_meta:
        (run_dir / "prompt_spread.json").write_text(
            json.dumps(extra_meta, indent=2) + "\n", encoding="utf-8"
        )
    return metrics


def run_linear_probe(
    spec: FoundationSpec,
    split_ref_path: Path,
    cache_path: Path,
    results_root: Path,
    *,
    run_id: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit LogisticRegression on cached embeddings (val-tuned)."""
    v_res = validate_split_ref(split_ref_path)
    if not v_res.is_valid:
        raise RuntimeError(f"Split failed leakage validation: {v_res.errors}")
    data = np.load(cache_path, allow_pickle=False)
    embs = data["embeddings"]
    cache_ids = data["image_id"]

    split_ref = json.loads(split_ref_path.read_text(encoding="utf-8"))
    with Path(split_ref["manifest_path"]).open("r", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    id_to_i = {str(iid): i for i, iid in enumerate(cache_ids.tolist())}
    by_sp: dict[str, list[tuple[int, dict[str, str]]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for r in rows:
        sp = str(r.get("split", ""))
        if sp in by_sp and str(r["image_id"]) in id_to_i:
            by_sp[sp].append((id_to_i[str(r["image_id"])], r))

    x_tr = embs[[i for i, _ in by_sp["train"]]]
    y_tr = np.array([LABEL_TO_ID[r["label"]] for _, r in by_sp["train"]])
    x_va = embs[[i for i, _ in by_sp["val"]]]
    y_va = np.array([LABEL_TO_ID[r["label"]] for _, r in by_sp["val"]])
    x_te = embs[[i for i, _ in by_sp["test"]]]

    best_clf: LogisticRegression | None = None
    best_auc = -1.0
    for c_val in (0.05, 0.25, 1.0, 5.0, 20.0):
        clf = LogisticRegression(
            C=c_val,
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_tr, y_tr)
        p_va = clf.predict_proba(x_va)[:, 1]
        auc = float(roc_auc_score(y_va, p_va)) if len(set(y_va)) > 1 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_clf = clf
    assert best_clf is not None
    p_va_best = best_clf.predict_proba(x_va)[:, 1]
    p_te_best = best_clf.predict_proba(x_te)[:, 1]
    tr_sources = tuple(sorted({str(r["source"]) for _, r in by_sp["train"]}))
    return _write_preds_and_eval(
        run_id,
        spec,
        "linear_probe",
        split_ref_path,
        results_root,
        [r for _, r in by_sp["val"]],
        p_va_best,
        [r for _, r in by_sp["test"]],
        p_te_best,
        tr_sources,
        seed=seed,
    )


def run_zero_shot_vlm(
    spec: FoundationSpec,
    split_ref_path: Path,
    cache_path: Path,
    results_root: Path,
    *,
    run_id: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate VLM zero-shot classification and prompt-template spread."""
    if not spec.is_vlm or not is_openclip_model(spec.model_name):
        raise ValueError(f"{spec.model_name} does not support zero-shot text")
    data = np.load(cache_path, allow_pickle=False)
    embs = data["embeddings"]
    cache_ids = data["image_id"]

    split_ref = json.loads(split_ref_path.read_text(encoding="utf-8"))
    with Path(split_ref["manifest_path"]).open("r", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    id_to_i = {str(iid): i for i, iid in enumerate(cache_ids.tolist())}
    by_sp: dict[str, list[tuple[int, dict[str, str]]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for r in rows:
        sp = str(r.get("split", ""))
        if sp in by_sp and str(r["image_id"]) in id_to_i:
            by_sp[sp].append((id_to_i[str(r["image_id"])], r))

    dev = get_device("auto")
    vlm = OpenCLIPClassifier(
        spec.model_name, freeze_backbone=True, train_top_k=0
    ).to(dev)
    vlm.eval()

    x_va = embs[[i for i, _ in by_sp["val"]]]
    x_te = embs[[i for i, _ in by_sp["test"]]]
    y_te = np.array([LABEL_TO_ID[r["label"]] for _, r in by_sp["test"]])

    prompt_aucs: list[dict[str, Any]] = []
    va_probs_all: list[np.ndarray] = []
    te_probs_all: list[np.ndarray] = []

    for neg_t, pos_t in A3_VLM_PROMPTS:
        txt = vlm.encode_text_prompts([neg_t, pos_t], device=dev).cpu().numpy()
        logit_scale = 20.0
        va_logits = (x_va @ txt.T) * logit_scale
        te_logits = (x_te @ txt.T) * logit_scale
        va_p = torch.softmax(torch.from_numpy(va_logits), dim=1)[:, 1].numpy()
        te_p = torch.softmax(torch.from_numpy(te_logits), dim=1)[:, 1].numpy()
        va_probs_all.append(va_p)
        te_probs_all.append(te_p)
        auc_te = (
            float(roc_auc_score(y_te, te_p)) if len(set(y_te)) > 1 else 0.5
        )
        prompt_aucs.append(
            {"neg_prompt": neg_t, "pos_prompt": pos_t, "test_auc": auc_te}
        )

    va_mean = np.mean(np.stack(va_probs_all, axis=0), axis=0)
    te_mean = np.mean(np.stack(te_probs_all, axis=0), axis=0)
    aucs = [float(p["test_auc"]) for p in prompt_aucs]
    spread = {
        "prompts": prompt_aucs,
        "auc_min": min(aucs),
        "auc_max": max(aucs),
        "auc_mean": mean(aucs),
        "auc_std": stdev(aucs) if len(aucs) > 1 else 0.0,
    }
    tr_sources = tuple(sorted({str(r["source"]) for _, r in by_sp["train"]}))
    return _write_preds_and_eval(
        run_id,
        spec,
        "zero_shot",
        split_ref_path,
        results_root,
        [r for _, r in by_sp["val"]],
        va_mean,
        [r for _, r in by_sp["test"]],
        te_mean,
        tr_sources,
        seed=seed,
        extra_meta=spread,
    )


def generate_a3_configs(config_dir: Path) -> list[Path]:
    """Generate Approach 3 fine-tuning TOML configs."""
    written: list[Path] = []
    splits = (
        ("pooled", "data/v2/splits/pooled_s42/split_ref.json"),
        ("loso_shenzhen", "data/v2/splits/loso_shenzhen_s42/split_ref.json"),
        (
            "loso_montgomery",
            "data/v2/splits/loso_montgomery_s42/split_ref.json",
        ),
        ("loso_nih", "data/v2/splits/loso_nih_s42/split_ref.json"),
    )
    ft_specs = (
        _SPEC_BY_TAG["xrv_chex"],
        _SPEC_BY_TAG["xrv_pc"],
        _SPEC_BY_TAG["xrv_all"],
        _SPEC_BY_TAG["biomedclip"],
        _SPEC_BY_TAG["clip_vitb32"],
    )
    for spec in ft_specs:
        for sp_name, sp_path in splits:
            for depth in ("last2", "full"):
                rid = f"a3_{spec.tag}_{sp_name}_{depth}_s42"
                payload: dict[str, Any] = {
                    "run_id": rid,
                    "approach": "a3_foundation",
                    "split_ref_path": sp_path,
                    "results_root": "results",
                    "model_name": spec.model_name,
                    "pretraining": spec.pretraining,
                    "transform_mode": "auto",
                    "augmentation": "clahe",
                    "finetune_depth": depth,
                    "loss_type": "ce_weighted",
                    "source_balanced_sampling": True,
                    "domain_technique": "baseline",
                    "epochs": 4,
                    "batch_size": spec.batch_size,
                    "learning_rate": 3e-4,
                    "backbone_lr": 3e-5,
                    "layer_decay": 0.75,
                    "warmup_ratio": 0.05,
                    "weight_decay": 0.05,
                    "patience": 3,
                    "target_size": [spec.input_size, spec.input_size],
                    "num_workers": 4,
                    "seed": 42,
                    "n_bootstrap": 300,
                    "contaminated_sources": list(spec.contaminated_sources),
                }
                written.append(
                    write_experiment_toml(config_dir / f"{rid}.toml", payload)
                )
    return written


def compute_umap_analysis(
    cache_dir: Path, out_json: Path, *, max_points: int = 1800, seed: int = 42
) -> dict[str, Any]:
    """Compute UMAP projections & disease-vs-source clustering silhouettes."""
    results: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    for npz_path in sorted(cache_dir.glob("*.npz")):
        tag = npz_path.stem
        arr = np.load(npz_path, allow_pickle=False)
        embs = arr["embeddings"]
        labels = arr["label"]
        sources = arr["source"]
        n = len(embs)
        if n > max_points:
            idx = np.sort(rng.choice(n, size=max_points, replace=False))
        else:
            idx = np.arange(n)
        sub_x = embs[idx]
        sub_y = labels[idx]
        sub_s = sources[idx]
        proj = UMAP(n_components=2, random_state=seed).fit_transform(sub_x)
        sil_disease = (
            float(silhouette_score(proj, sub_y))
            if len(set(sub_y)) > 1
            else 0.0
        )
        sil_source = (
            float(silhouette_score(proj, sub_s))
            if len(set(sub_s)) > 1
            else 0.0
        )
        results[tag] = {
            "n_points": int(len(idx)),
            "silhouette_disease": round(sil_disease, 4),
            "silhouette_source": round(sil_source, 4),
            "points": [
                {
                    "x": round(float(proj[i, 0]), 3),
                    "y": round(float(proj[i, 1]), 3),
                    "label": int(sub_y[i]),
                    "source": str(sub_s[i]),
                }
                for i in range(min(600, len(idx)))
            ],
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def build_a3_summary(results_root: Path) -> dict[str, Any]:
    """Summarize clean vs contaminated foundation runs across protocols."""
    a3_dir = results_root / "a3_foundation"
    runs: list[dict[str, Any]] = []
    if a3_dir.is_dir():
        for mp in sorted(a3_dir.glob("*/metrics.json")):
            runs.append(json.loads(mp.read_text(encoding="utf-8")))
    clean_runs = [
        r
        for r in runs
        if not set(r.get("test_sources", []))
        & set(r.get("flags", {}).get("contaminated_sources", []))
    ]
    clean_ranked = sorted(
        clean_runs,
        key=lambda r: float(r["overall"]["roc_auc"]["value"]),
        reverse=True,
    )
    summary = {
        "n_runs_total": len(runs),
        "n_runs_clean": len(clean_runs),
        "best_clean_run_id": (
            clean_ranked[0]["run_id"] if clean_ranked else None
        ),
        "best_clean_roc_auc": (
            clean_ranked[0]["overall"]["roc_auc"]["value"]
            if clean_ranked
            else None
        ),
    }
    a3_dir.mkdir(parents=True, exist_ok=True)
    (a3_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
