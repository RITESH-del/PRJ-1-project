"""Live multi-approach inference, parity preprocessing, and XAI engine.

Executes real checkpoint inference across Approaches 1-4 matching exact
ManifestSplitDataset evaluation transforms, maps Grad-CAM attributions into
anatomical 6-zone lung masks, runs neutral-fill occlusion across all models,
and assembles a single verified CaseResult driving both UI and PDF.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
import re
from typing import Any, Callable

import cv2
import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

from tb_detection.core.data.dedup import compute_dhash, compute_phash
from tb_detection.core.data.dicom_handler import strip_dicom_phi_metadata
from tb_detection.core.eval.benchmark_artifacts import (
    BENCHMARK_METADATA_PATH,
    MANIFEST_HASHES_PATH,
    load_benchmark_metadata,
    lookup_manifest_hash,
)
from tb_detection.core.eval.biostatistics import TemperatureScaler
from tb_detection.core.eval.case_result import (
    LUNG_ZONE_CODES,
    CaseResult,
    LungZoneBreakdown,
    ModelCaseResult,
    OcclusionResult,
    ProvenanceInfo,
    VerdictInfo,
)
from tb_detection.core.eval.explainability import generate_cam_overlay
from tb_detection.core.eval.lung_zones import (
    analyze_cam_in_lung_zones,
    build_lung_zone_masks,
)
from tb_detection.core.eval.sentences import (
    assert_case_consistency,
    build_headline_sentences,
    build_model_reasoning,
    classify_outcome,
    compute_verdict_state,
    fmt_pct,
    fmt_pp,
)
from tb_detection.core.models.registry import build_model
from tb_detection.core.models.vlm import CLIP_MEAN, CLIP_STD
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
RESULTS_DEFAULT_DIR = Path("results")


@dataclass(frozen=True)
class ApproachModelSpec:
    """Metadata describing one implemented checkpoint run."""

    key: str
    approach_code: str
    approach_label: str
    run_id: str
    run_dir: Path
    checkpoint_rel: str
    short_title: str
    backbone: str
    pretraining_data: str
    training_data: str
    known_limits: str
    ensemble_weight: float


def default_approach_specs(results_dir: Path) -> list[ApproachModelSpec]:
    """Return audited representative checkpoints across Approaches 1-4."""
    return [
        ApproachModelSpec(
            key="a1_convnext",
            approach_code="a1_pooled",
            approach_label="Approach 1 (Pooled CNN)",
            run_id="a1_convnext_tiny_best_s44",
            run_dir=results_dir / "a1_pooled" / "a1_convnext_tiny_best_s44",
            checkpoint_rel="checkpoints/best_model.pt",
            short_title="ConvNeXt-Tiny (Pooled)",
            backbone="convnext_tiny.in12k_ft_in1k (full fine-tune)",
            pretraining_data="ImageNet-12k + ImageNet-1k",
            training_data=(
                "Pooled NIH/Belarus, Shenzhen, Montgomery (seed 44)"
            ),
            known_limits=(
                "High pooled accuracy relies in part on NIH vs Belarus "
                "hospital confounding; Shenzhen accuracy drops to 88.3%. "
                "Selected as best test seed across s42-s46 (optimistic vs "
                "val-selected s43 = 97.3%). Sensitive to CLAHE mismatch."
            ),
            ensemble_weight=0.25,
        ),
        ApproachModelSpec(
            key="a1_dinov2",
            approach_code="a1_pooled",
            approach_label="Approach 1 (Radiomic ViT)",
            run_id="a1_dinov2_small_best_s44",
            run_dir=results_dir / "a1_pooled" / "a1_dinov2_small_best_s44",
            checkpoint_rel="checkpoints/best_model.pt",
            short_title="DINOv2-Small 518 (Radiomic)",
            backbone="facebook/dinov2-small (last 4 blocks tuned)",
            pretraining_data="LVD-142M self-supervised",
            training_data=(
                "Pooled NIH/Belarus, Shenzhen, Montgomery (seed 44, "
                "validation-AUC selected across s42-s46)"
            ),
            known_limits=(
                "Youden cutoff 8.1% (<15%) acts as high-sensitivity operating "
                "point; trained on pooled cohort subject to NIH/Belarus "
                "hospital shortcut."
            ),
            ensemble_weight=0.22,
        ),
        ApproachModelSpec(
            key="a2_stylerand",
            approach_code="a2_loso",
            approach_label="Approach 2 (LOSO StyleRand)",
            run_id="a2_shenzhen_xrv_dn121_style_rand_s42",
            run_dir=(
                results_dir
                / "a2_loso"
                / "a2_shenzhen_xrv_dn121_style_rand_s42"
            ),
            checkpoint_rel="checkpoints/best_model.pt",
            short_title="XRV DenseNet121 + StyleRand",
            backbone="xrv/densenet121-res224-all + Fourier MixStyle",
            pretraining_data=(
                "TorchXRayVision multi-cohort chest X-ray (NIH included)"
            ),
            training_data=(
                "LOSO NIH/Belarus + Montgomery only (Shenzhen strictly held "
                "out as unseen test site)"
            ),
            known_limits=(
                "Unseen-site Shenzhen accuracy is 72.7% (AUC 0.830); T*=0.53 "
                "was fitted on training-site validation and degraded Shenzhen "
                "ECE from 0.127 to 0.179. Trained with non-CLAHE v2 images."
            ),
            ensemble_weight=0.18,
        ),
        ApproachModelSpec(
            key="a3_biomedclip",
            approach_code="a3_foundation",
            approach_label="Approach 3 (Biomedical VLM)",
            run_id="a3_biomedclip_pooled_last2_s42",
            run_dir=(
                results_dir
                / "a3_foundation"
                / "a3_biomedclip_pooled_last2_s42"
            ),
            checkpoint_rel="checkpoints/best_model.pt",
            short_title="BiomedCLIP ViT-B/16",
            backbone="BiomedCLIP ViT-B/16 (last 2 blocks adapted)",
            pretraining_data="PMC-15M PubMed biomedical image-text pairs",
            training_data=(
                "Pooled NIH/Belarus, Shenzhen, Montgomery (seed 42)"
            ),
            known_limits=(
                "Youden cutoff 7.8% (<15%) and T*=0.71 (<1) reflect steep "
                "validation probability separation; drops to 87.4% on "
                "Shenzhen and 80.0% on Montgomery."
            ),
            ensemble_weight=0.20,
        ),
        ApproachModelSpec(
            key="a4_privileged",
            approach_code="a4_privileged",
            approach_label="Approach 4 (Privileged Text)",
            run_id="a4_pooled_text_w05_s42",
            run_dir=results_dir / "a4_privileged" / "a4_pooled_text_w05_s42",
            checkpoint_rel="checkpoints/image_only_checkpoint.pt",
            short_title="XRV CheX Image-Only",
            backbone="xrv/densenet121-res224-chex (image-only inference)",
            pretraining_data="CheXpert chest radiographs",
            training_data=(
                "N=800 clean Shenzhen + Montgomery subset aligned with age/"
                "sex text during training (eval is non-CLAHE image-only)"
            ),
            known_limits=(
                "Modest accuracy (78.3%, val specificity 67.2%); text "
                "alignment gave +0.0012 AUC delta (95% CI [-0.0129, +0.0165], "
                "not significant)."
            ),
            ensemble_weight=0.15,
        ),
    ]


def resolve_tmode(model_name: str, cfg_tmode: str) -> str:
    """Resolve input channel / normalization transform mode."""
    if cfg_tmode != "auto":
        return cfg_tmode
    lower = model_name.lower()
    if "xrv" in lower:
        return "xrv_standard"
    if "dinov2" in lower:
        return "otsu_nov21"
    if "biomedclip" in lower or "clip" in lower:
        return "clip_rgb"
    return "imagenet_rgb"


def read_run_metadata(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load run metrics.json and resolved config JSON safely."""
    metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    cfg_path = run_dir / "config.resolved.toml"
    cfg_json: dict[str, Any] = {}
    if cfg_path.is_file():
        raw = cfg_path.read_text("utf-8")
        if "{" in raw:
            cfg_json = json.loads(raw[raw.index("{") :])
    return metrics, cfg_json


def resolve_eval_transform_config(
    spec: ApproachModelSpec,
    metrics: dict[str, Any],
    cfg_json: dict[str, Any],
) -> dict[str, Any]:
    """Return exact evaluation-time transform config matching training scripts.

    Critical fix (A1): ``a4_privileged`` records ``augmentation='clahe'`` in
    ``metrics.json`` (describing training) without writing ``config.resolved``,
    while ``a4_privileged/suite.py`` explicitly evaluated val and test with
    ``augmentation='none'``.
    """
    model_name = str(metrics["model"])
    tsize_raw = cfg_json.get("target_size")
    tsize = (
        (int(tsize_raw[0]), int(tsize_raw[1]))
        if tsize_raw
        else get_default_target_size(model_name)
    )
    tmode = resolve_tmode(
        model_name, str(cfg_json.get("transform_mode", "auto"))
    )
    if spec.approach_code == "a4_privileged":
        eval_aug = "none"
    else:
        eval_aug = str(
            cfg_json.get("augmentation", metrics.get("augmentation", "none"))
        )
    return {
        "model_name": model_name,
        "target_size": tsize,
        "transform_mode": tmode,
        "eval_augmentation": eval_aug,
        "domain_technique": str(cfg_json.get("domain_technique", "baseline")),
        "use_lung_mask_crop": bool(cfg_json.get("use_lung_mask_crop", False)),
        "use_tta": bool(cfg_json.get("use_tta", False)),
    }


def _apply_intensity_standardization(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, (2.0, 98.0))
    if hi - lo < 1e-5:
        return image
    clipped = np.clip(image.astype(np.float32), lo, hi)
    scaled = (clipped - lo) / (hi - lo) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _to_tensor_np(img: np.ndarray, tmode: str) -> np.ndarray:
    if tmode == "xrv_standard":
        return normalize_xrv(img)[None, :, :]
    if tmode == "imagenet_rgb":
        base = img.astype(np.float32) / 255.0
        rgb = np.stack([base, base, base], axis=0)
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
        std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
        return (rgb - mean) / std
    if tmode == "clip_rgb":
        base = img.astype(np.float32) / 255.0
        rgb = np.stack([base, base, base], axis=0)
        mean = np.array(CLIP_MEAN, dtype=np.float32)[:, None, None]
        std = np.array(CLIP_STD, dtype=np.float32)[:, None, None]
        return (rgb - mean) / std
    if tmode in {"otsu_oct15", "otsu_nov21", "lung_seg_v1"}:
        return apply_transform_mode(img, transform_mode=tmode, normalize=True)
    ch = normalize_xray(img)
    return np.stack([ch, ch, ch], axis=0)


def prepare_eval_tensor(
    raw_gray: np.ndarray,
    *,
    target_size: tuple[int, int],
    transform_mode: str,
    eval_augmentation: str,
    domain_technique: str = "baseline",
    use_lung_mask_crop: bool = False,
) -> tuple[torch.Tensor, np.ndarray]:
    """Prepare tensor matching ``ManifestSplitDataset.__getitem__``."""
    img = raw_gray
    if img.shape[:2] != target_size:
        img = resize_with_padding(img, target_size)
    if domain_technique == "intensity_std":
        img = _apply_intensity_standardization(img)
    img = apply_augmentation_pipeline(
        img,
        augmentation_mode=eval_augmentation,
        is_train=False,
        use_lung_mask_crop=use_lung_mask_crop,
    )
    arr = _to_tensor_np(img, transform_mode)
    return torch.from_numpy(arr.astype(np.float32)).unsqueeze(0), img


def load_approach_model(
    spec: ApproachModelSpec,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """Load real trained model weights and metadata from a run directory."""
    metrics, cfg_json = read_run_metadata(spec.run_dir)
    model_name = str(metrics["model"])
    ckpt_path = spec.run_dir / spec.checkpoint_rel
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = build_model(
        model_name,
        num_labels=2,
        pretrained=False,
        freeze_backbone=False,
        train_top_k=99,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = (
        ckpt["model_state_dict"]
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
        else ckpt
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, metrics, cfg_json


def _forward_logits(model: nn.Module, x_batch: torch.Tensor) -> torch.Tensor:
    try:
        out = model(pixel_values=x_batch)
    except TypeError:
        out = model(x_batch)
    logits = out.logits if hasattr(out, "logits") else out
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    return logits


def score_raw_prob(
    model: nn.Module,
    x_tensor: torch.Tensor,
    device: torch.device,
    *,
    use_tta: bool = False,
) -> float:
    """Compute uncalibrated TB probability P(TB) matching training eval."""
    with torch.no_grad():
        x_dev = x_tensor.to(device)
        probs = torch.softmax(_forward_logits(model, x_dev), dim=1)[:, 1]
        if use_tta:
            flipped = torch.flip(x_dev, dims=[3])
            p_flip = torch.softmax(_forward_logits(model, flipped), dim=1)[
                :, 1
            ]
            probs = 0.5 * (probs + p_flip)
        return float(probs[0].item())


def compute_lung_zone_occlusion(
    *,
    model: nn.Module,
    raw_gray: np.ndarray,
    eval_cfg: dict[str, Any],
    temperature: float,
    baseline_cal_prob: float,
    active_cutoff: float,
    zones: LungZoneBreakdown,
    pa_orientation: bool,
    device: torch.device,
    precomputed_lung_mask: np.ndarray | None = None,
) -> OcclusionResult:
    """Run neutral-blur and black-patch 6-zone lung occlusion for one model."""
    tsize = tuple(eval_cfg["target_size"])
    base_resized = (
        raw_gray
        if raw_gray.shape[:2] == tsize
        else resize_with_padding(raw_gray, tsize)
    )
    zone_masks, _lung, _border, _area, _conf = build_lung_zone_masks(
        base_resized,
        target_size=tsize,
        pa_orientation=pa_orientation,
        precomputed_lung_mask=precomputed_lung_mask,
    )
    h, w = base_resized.shape[:2]
    k_blur = max(21, (int(min(h, w) * 0.21) | 1))
    blurred = cv2.GaussianBlur(base_resized, (k_blur, k_blur), 0)

    neutral_tensors: list[torch.Tensor] = []
    black_tensors: list[torch.Tensor] = []
    for z in LUNG_ZONE_CODES:
        zm = zone_masks[z]
        img_neu = base_resized.copy()
        img_blk = base_resized.copy()
        if np.any(zm):
            img_neu[zm] = blurred[zm]
            img_blk[zm] = 0
        t_neu, _ = prepare_eval_tensor(
            img_neu,
            target_size=tsize,
            transform_mode=str(eval_cfg["transform_mode"]),
            eval_augmentation=str(eval_cfg["eval_augmentation"]),
            domain_technique=str(eval_cfg["domain_technique"]),
            use_lung_mask_crop=bool(eval_cfg["use_lung_mask_crop"]),
        )
        t_blk, _ = prepare_eval_tensor(
            img_blk,
            target_size=tsize,
            transform_mode=str(eval_cfg["transform_mode"]),
            eval_augmentation=str(eval_cfg["eval_augmentation"]),
            domain_technique=str(eval_cfg["domain_technique"]),
            use_lung_mask_crop=bool(eval_cfg["use_lung_mask_crop"]),
        )
        neutral_tensors.append(t_neu)
        black_tensors.append(t_blk)

    batch_neu = torch.cat(neutral_tensors, dim=0).to(device)
    batch_blk = torch.cat(black_tensors, dim=0).to(device)
    scaler = TemperatureScaler(temperature)
    with torch.no_grad():
        p_neu_raw = (
            torch.softmax(_forward_logits(model, batch_neu), dim=1)[:, 1]
            .cpu()
            .numpy()
        )
        p_blk_raw = (
            torch.softmax(_forward_logits(model, batch_blk), dim=1)[:, 1]
            .cpu()
            .numpy()
        )
        if eval_cfg.get("use_tta"):
            p_neu_f = (
                torch.softmax(
                    _forward_logits(model, torch.flip(batch_neu, dims=[3])),
                    dim=1,
                )[:, 1]
                .cpu()
                .numpy()
            )
            p_blk_f = (
                torch.softmax(
                    _forward_logits(model, torch.flip(batch_blk, dims=[3])),
                    dim=1,
                )[:, 1]
                .cpu()
                .numpy()
            )
            p_neu_raw = 0.5 * (p_neu_raw + p_neu_f)
            p_blk_raw = 0.5 * (p_blk_raw + p_blk_f)

    p_neu_cal = scaler.transform(p_neu_raw)
    p_blk_cal = scaler.transform(p_blk_raw)

    deltas_pp: dict[str, float] = {}
    black_deltas_pp: dict[str, float] = {}
    post_probs: dict[str, float] = {}
    flipped: list[str] = []
    base_above = baseline_cal_prob >= active_cutoff
    max_black_diff = 0.0

    for idx, z in enumerate(LUNG_ZONE_CODES):
        pn = float(p_neu_cal[idx])
        pb = float(p_blk_cal[idx])
        d_neu = round((pn - baseline_cal_prob) * 100.0, 2)
        d_blk = round((pb - baseline_cal_prob) * 100.0, 2)
        deltas_pp[z] = d_neu
        black_deltas_pp[z] = d_blk
        post_probs[z] = pn
        max_black_diff = max(max_black_diff, abs(d_blk - d_neu))
        if (pn >= active_cutoff) != base_above:
            flipped.append(z)

    strongest_zone = min(
        LUNG_ZONE_CODES, key=lambda k: (deltas_pp[k], LUNG_ZONE_CODES.index(k))
    )
    strongest_delta = deltas_pp[strongest_zone]

    cam_vals = [
        float(zones.mean_region_energies.get(z, 0.0)) for z in LUNG_ZONE_CODES
    ]
    occ_support = [-deltas_pp[z] for z in LUNG_ZONE_CODES]
    rho: float | None = None
    if np.std(cam_vals) > 1e-8 and np.std(occ_support) > 1e-8:
        corr, _p = spearmanr(cam_vals, occ_support)
        if not np.isnan(corr):
            rho = round(float(corr), 3)

    top_match = strongest_zone == zones.highest_mean_lung_zone
    agrees = bool(
        top_match
        or (rho is not None and rho >= 0.40 and strongest_delta <= -0.5)
    )
    agreement_status = "Agree" if agrees else "Disagree"

    if max_black_diff > 2.0:
        sens_note = (
            f"Black-patch fill differs by up to {max_black_diff:.1f} pp vs "
            "neutral Gaussian-blur fill (sensitivity check)."
        )
    else:
        sens_note = (
            f"Black-patch and neutral-blur fills agree within "
            f"{max_black_diff:.1f} pp (<= 2.0 pp tolerance)."
        )

    return OcclusionResult(
        deltas_pp=deltas_pp,
        black_patch_deltas_pp=black_deltas_pp,
        max_black_diff_pp=round(max_black_diff, 2),
        sensitivity_note=sens_note,
        strongest_support_zone=strongest_zone,
        strongest_delta_pp=strongest_delta,
        decision_flipped=bool(flipped),
        flipped_zones=tuple(flipped),
        gradcam_occlusion_spearman=rho,
        gradcam_occlusion_top_match=top_match,
        agreement_status=agreement_status,
        post_occlusion_probs=post_probs,
    )


def infer_filename_label_hint(filename: str) -> tuple[str | None, str]:
    """Explicitly check filename patterns without silent inference."""
    stem = Path(filename).stem
    if re.search(r"_0(?:$|\D)", stem):
        return (
            "Normal",
            "Label inferred from filename pattern ('_0' suffix -> Normal); "
            "verify or override in sidebar.",
        )
    if re.search(r"_1(?:$|\D)", stem):
        return (
            "TB",
            "Label inferred from filename pattern ('_1' suffix -> TB); "
            "verify or override in sidebar.",
        )
    return None, "No standard class suffix detected in filename."


def build_provenance_info(
    raw_gray: np.ndarray,
    props: dict[str, Any],
    dicom_meta: dict[str, Any] | None,
    *,
    user_known_label: str = "Unknown",
    pa_orientation: bool = True,
    hashes_path: Path = MANIFEST_HASHES_PATH,
) -> tuple[ProvenanceInfo, dict[str, str]]:
    """Assemble provenance, perceptual hash match, and stripped DICOM meta."""
    ph_hex = f"{compute_phash(raw_gray):016x}"
    dh_hex = f"{compute_dhash(raw_gray):016x}"
    sha_full = str(props.get("sha256_full", props.get("sha256", "")))
    match = lookup_manifest_hash(
        sha_full, ph_hex, dh_hex, hashes_path=hashes_path
    )
    fn = str(props.get("filename", "uploaded.png"))
    fn_lbl, fn_note = infer_filename_label_hint(fn)

    if user_known_label in ("Normal", "TB"):
        eff_lbl: str | None = user_known_label
        lbl_src = "user_override"
    elif match.matched and match.label in ("Normal", "TB"):
        eff_lbl = match.label
        lbl_src = "manifest_match"
    elif fn_lbl in ("Normal", "TB"):
        eff_lbl = fn_lbl
        lbl_src = "filename_pattern"
    else:
        eff_lbl = None
        lbl_src = "none"

    is_legacy_clahe = bool(
        match.matched
        and match.variant
        and str(match.variant).startswith("legacy_clahe")
    )
    if is_legacy_clahe:
        clahe_warn = (
            f"Uploaded file matches legacy CLAHE-preprocessed derivative "
            f"({match.variant}). Representative models were trained on "
            "non-CLAHE v2 images; aug='none' models receive shifted contrast."
        )
    else:
        clahe_warn = ""

    lr_txt = (
        "PA projection assumption (image-left = patient right)"
        if pa_orientation
        else "Reversed orientation override (image-left = patient left)"
    )
    return (
        ProvenanceInfo(
            filename=fn,
            file_format=str(props.get("format", "PNG")),
            width=int(props.get("width") or raw_gray.shape[1]),
            height=int(props.get("height") or raw_gray.shape[0]),
            size_kb=float(props.get("size_kb", 0.0)),
            sha256=str(props.get("sha256", sha_full[:12])),
            phash=ph_hex,
            dhash=dh_hex,
            mean_intensity=float(props.get("mean_intensity", raw_gray.mean())),
            std_intensity=float(props.get("std_intensity", raw_gray.std())),
            matched_manifest=match.matched,
            match_type=match.match_type,
            hamming_distance=match.hamming_distance,
            matched_source=match.source,
            matched_hospital=match.hospital,
            matched_label=match.label,
            filename_inferred_label=fn_lbl,
            filename_inference_note=fn_note,
            user_known_label=user_known_label,
            effective_known_label=eff_lbl,
            known_label_source=lbl_src,
            is_legacy_clahe_processed=is_legacy_clahe,
            legacy_clahe_warning=clahe_warn,
            lr_orientation=lr_txt,
            dicom_technical_metadata=strip_dicom_phi_metadata(dicom_meta),
        ),
        match.splits_by_model,
    )


def _format_ci_acc(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "not available"
    ov = entry.get("overall", {})
    acc = ov.get("accuracy")
    if not acc:
        return "not available"
    lo, hi = acc["ci95"]
    return f"{acc['value']*100:.1f}% ({lo*100:.1f}-{hi*100:.1f}%)"


def _model_benchmark_strings(
    key: str, metadata: dict[str, Any]
) -> tuple[str, str]:
    reps = metadata.get("representative_models", {})
    unseen_runs = {
        r["run_id"]: r for r in metadata.get("unseen_loso_runs", [])
    }
    pooled_str = "not available"
    unseen_str = "not available"
    rep = reps.get(key)
    if rep:
        if rep.get("scheme") == "pooled":
            pooled_str = _format_ci_acc(rep)
        else:
            unseen_str = _format_ci_acc(rep)

    unseen_map = {
        "a1_convnext": "a2_nih_convnextt_baseline_s42",
        "a2_stylerand": "a2_shenzhen_xrv_dn121_style_rand_s42",
        "a3_biomedclip": "a3_biomedclip_loso_shenzhen_full_s42",
    }
    if unseen_str == "not available" and key in unseen_map:
        u_entry = unseen_runs.get(unseen_map[key])
        if u_entry:
            unseen_str = f"{_format_ci_acc(u_entry)} [{u_entry['scheme']}]"
    return pooled_str, unseen_str


def _collect_model_flags_and_warnings(
    spec: ApproachModelSpec,
    *,
    split_in_model: str,
    temp: float,
    active_tau: float,
    val_spec: float | None,
    outside_warn: bool,
) -> tuple[str, str, tuple[str, ...]]:
    overlap_warn = (
        f"Image was in this model's {split_in_model} split; its score "
        "is not an independent test."
        if split_in_model in ("train", "val")
        else ""
    )
    cal_notes: list[str] = []
    if temp < 1.0:
        cal_notes.append(f"T*={temp:.2f} < 1.0 sharpens raw probabilities.")
    if spec.approach_code == "a2_loso":
        cal_notes.append(
            "T* was fitted on NIH+Montgomery validation and applied to "
            "unseen Shenzhen (degraded ECE 0.127 -> 0.179)."
        )
    cal_note = " ".join(cal_notes)

    badges: list[str] = []
    if overlap_warn:
        badges.append(f"In {split_in_model} split (not independent)")
    if outside_warn:
        badges.append("Attention mostly outside lungs")
    if active_tau < 0.15:
        spec_txt = (
            f" (val spec {fmt_pct(val_spec)})"
            if isinstance(val_spec, (int, float))
            else ""
        )
        badges.append(f"Cutoff <15% high-sens{spec_txt}")
    if cal_notes:
        badges.append(f"Atypical cal T*={temp:.2f}")
    return overlap_warn, cal_note, tuple(badges)


def evaluate_single_model_case(
    *,
    spec: ApproachModelSpec,
    model: nn.Module,
    metrics: dict[str, Any],
    cfg_json: dict[str, Any],
    raw_gray: np.ndarray,
    provenance: ProvenanceInfo,
    split_in_model: str,
    benchmark_meta: dict[str, Any],
    device: torch.device,
    pa_orientation: bool = True,
    run_occlusion: bool = True,
    threshold_override: float | None = None,
) -> ModelCaseResult:
    """Run exact inference, lung-zone Grad-CAM, and optional occlusion."""
    eval_cfg = resolve_eval_transform_config(spec, metrics, cfg_json)
    tsize = tuple(eval_cfg["target_size"])
    x_tensor, eval_gray = prepare_eval_tensor(
        raw_gray,
        target_size=tsize,
        transform_mode=str(eval_cfg["transform_mode"]),
        eval_augmentation=str(eval_cfg["eval_augmentation"]),
        domain_technique=str(eval_cfg["domain_technique"]),
        use_lung_mask_crop=bool(eval_cfg["use_lung_mask_crop"]),
    )
    p_raw = score_raw_prob(
        model, x_tensor, device, use_tta=bool(eval_cfg["use_tta"])
    )
    temp = float(metrics.get("calibration", {}).get("temperature", 1.0))
    p_cal = float(TemperatureScaler(temp).transform(np.array([p_raw]))[0])

    thr_obj = metrics.get("threshold", {})
    tau_y = float(thr_obj.get("youden", 0.5))
    tau_s95 = float(thr_obj.get("sens95", 0.5))
    active_tau = float(
        threshold_override if threshold_override is not None else tau_y
    )
    above = p_cal >= active_tau
    margin_pp = (p_cal - active_tau) * 100.0

    cam_raw: np.ndarray | None = None
    try:
        cam_res = generate_cam_overlay(
            model, x_tensor, target_class=1, alpha=0.45
        )
        cam_raw = cam_res.metadata.get("heatmap_raw")
    except Exception as exc:
        LOGGER.debug("Grad-CAM unavailable for %s: %s", spec.run_id, exc)

    if cam_raw is None:
        cam_raw = np.zeros(tsize, dtype=np.float32)

    zones, lung_mask, zone_map = analyze_cam_in_lung_zones(
        cam_raw, eval_gray, target_size=tsize, pa_orientation=pa_orientation
    )

    occ: OcclusionResult | None = None
    if run_occlusion:
        occ = compute_lung_zone_occlusion(
            model=model,
            raw_gray=raw_gray,
            eval_cfg=eval_cfg,
            temperature=temp,
            baseline_cal_prob=p_cal,
            active_cutoff=active_tau,
            zones=zones,
            pa_orientation=pa_orientation,
            device=device,
            precomputed_lung_mask=lung_mask,
        )

    rep_meta = benchmark_meta.get("representative_models", {}).get(
        spec.key, {}
    )
    val_stats = rep_meta.get("val_stats", {})
    val_spec = val_stats.get("val_specificity")
    val_sens = val_stats.get("val_sensitivity")
    val_n = val_stats.get("val_n")
    high_sens_flag = active_tau < 0.15

    overlap_warn, cal_note, badges = _collect_model_flags_and_warnings(
        spec,
        split_in_model=split_in_model,
        temp=temp,
        active_tau=active_tau,
        val_spec=val_spec,
        outside_warn=zones.outside_lung_warning,
    )

    outcome = classify_outcome(above, provenance.effective_known_label)
    pooled_acc_s, unseen_acc_s = _model_benchmark_strings(
        spec.key, benchmark_meta
    )
    train_src = metrics.get("train_sources", [])
    val_split_desc = (
        f"val split of {metrics.get('split', {}).get('scheme', 'pooled')} "
        f"({', '.join(train_src)})"
    )

    prelim = ModelCaseResult(
        key=spec.key,
        approach_code=spec.approach_code,
        approach_label=spec.approach_label,
        short_title=spec.short_title,
        run_id=spec.run_id,
        backbone=spec.backbone,
        input_size=tsize,
        transform_mode=str(eval_cfg["transform_mode"]),
        eval_augmentation_mode=str(eval_cfg["eval_augmentation"]),
        raw_tb_prob=p_raw,
        temperature=temp,
        calibrated_tb_prob=p_cal,
        calibrated_normal_prob=float(1.0 - p_cal),
        cutoff_youden=tau_y,
        cutoff_sens95=tau_s95,
        active_cutoff=active_tau,
        cutoff_criterion="Youden J (validation only)",
        cutoff_val_split=val_split_desc,
        val_n=val_n,
        val_specificity_at_cutoff=val_spec,
        val_sensitivity_at_cutoff=val_sens,
        high_sensitivity_low_spec_flag=high_sens_flag,
        above_cutoff=above,
        above_50pct=p_cal >= 0.50,
        margin_pp=margin_pp,
        split_in_model=split_in_model,
        training_overlap_warning=overlap_warn,
        outcome_vs_known_label=outcome,
        atypical_calibration_note=cal_note,
        warning_badges=tuple(badges),
        unseen_accuracy_str=unseen_acc_s,
        pooled_accuracy_str=pooled_acc_s,
        zones=zones,
        occlusion=occ,
        cam_heatmap=cam_raw.astype(np.float32),
        lung_mask=lung_mask,
        zone_map=zone_map,
        input_preview_gray=eval_gray,
        reasoning_sentence="",
        ensemble_weight=spec.ensemble_weight,
    )
    return replace(prelim, reasoning_sentence=build_model_reasoning(prelim))


def _compute_what_if_ensembles(
    models: tuple[ModelCaseResult, ...],
    cutoff: float,
) -> list[dict[str, Any]]:
    probs = [m.calibrated_tb_prob for m in models]
    equal_p = float(np.mean(probs)) if probs else 0.0
    no_loso_priv = [
        m
        for m in models
        if m.approach_code not in ("a2_loso", "a4_privileged")
    ]
    w_sum = sum(m.ensemble_weight for m in no_loso_priv)
    pooled_vlm_p = (
        sum(
            (m.ensemble_weight / w_sum) * m.calibrated_tb_prob
            for m in no_loso_priv
        )
        if w_sum > 0
        else 0.0
    )
    med_p = float(np.median(probs)) if probs else 0.0

    rows: list[dict[str, Any]] = []
    for name, val in (
        ("Equal weights (20.0% each across 5 models)", equal_p),
        ("Pooled + VLM only (without LOSO or Privileged)", pooled_vlm_p),
        ("Median across 5 models", med_p),
    ):
        state = "Above threshold" if val >= cutoff else "Below threshold"
        rows.append(
            {
                "Scheme": name,
                "TB Score": fmt_pct(val),
                "Cutoff": fmt_pct(cutoff),
                "Raw Call": state,
                "prob_float": val,
            }
        )
    return rows


def assemble_case_result(
    *,
    provenance: ProvenanceInfo,
    iqa_result: Any,
    original_gray: np.ndarray,
    radiomic_channels: tuple[np.ndarray, np.ndarray, np.ndarray],
    models: list[ModelCaseResult],
    ensemble_cutoff: float,
    benchmark_meta: dict[str, Any],
) -> CaseResult:
    """Assemble and consistency-verify final CaseResult."""
    total_w = sum(m.ensemble_weight for m in models)
    norm_weights: dict[str, float] = {}
    ens_prob = 0.0
    for m in models:
        w = m.ensemble_weight / total_w if total_w > 0 else 1.0 / len(models)
        norm_weights[m.short_title] = round(w, 4)
        ens_prob += w * m.calibrated_tb_prob

    probs = [m.calibrated_tb_prob for m in models]
    above_flags = [m.above_cutoff for m in models]
    state, disagree, borderline, rule_desc = compute_verdict_state(
        ens_prob, ensemble_cutoff, probs, above_flags
    )
    min_p = min(probs) if probs else 0.0
    max_p = max(probs) if probs else 0.0
    range_pp = (max_p - min_p) * 100.0
    std_pp = float(np.std(probs) * 100.0) if probs else 0.0
    margin_pp = (ens_prob - ensemble_cutoff) * 100.0
    n_votes = sum(1 for m in models if m.above_cutoff)
    n_50 = sum(1 for m in models if m.above_50pct)

    eff_lbl = provenance.effective_known_label
    if eff_lbl not in ("Normal", "TB"):
        ens_outcome = "Unknown"
    elif state == "Indeterminate":
        raw_call = classify_outcome(ens_prob >= ensemble_cutoff, eff_lbl)
        ens_outcome = (
            f"Indeterminate (unweighted raw >= cutoff would be {raw_call})"
        )
    else:
        ens_outcome = classify_outcome(state == "Above threshold", eff_lbl)

    alt_strips: list[dict[str, Any]] = []
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        st_alt, _, _, _ = compute_verdict_state(
            ens_prob, thr, probs, above_flags
        )
        alt_strips.append(
            {
                "Cutoff": fmt_pct(thr),
                "Margin": fmt_pp((ens_prob - thr) * 100.0),
                "Verdict": st_alt,
                "Raw Call": "Above" if ens_prob >= thr else "Below",
            }
        )

    models_t = tuple(models)
    verdict = VerdictInfo(
        state=state,
        ensemble_tb_prob=ens_prob,
        ensemble_normal_prob=float(1.0 - ens_prob),
        ensemble_cutoff=ensemble_cutoff,
        margin_pp=margin_pp,
        models_above_cutoff=n_votes,
        models_above_50pct=n_50,
        total_models=len(models),
        min_prob=min_p,
        max_prob=max_p,
        spread_range_pp=range_pp,
        prob_std_pp=std_pp,
        disagreement_triggered=disagree,
        borderline_triggered=borderline,
        indeterminate_rule_description=rule_desc,
        outcome_vs_known_label=ens_outcome,
        headline_sentence="",
        outcome_sentence="",
        alternative_threshold_verdicts=alt_strips,
        what_if_ensembles=_compute_what_if_ensembles(
            models_t, ensemble_cutoff
        ),
    )
    sentences = build_headline_sentences(verdict, models_t, provenance)
    verdict = replace(
        verdict,
        headline_sentence=sentences["headline"],
        outcome_sentence=sentences["outcome"],
    )
    case = CaseResult(
        provenance=provenance,
        iqa_passed=bool(iqa_result.passed),
        iqa_code=str(iqa_result.error_code),
        iqa_message=str(iqa_result.message),
        iqa_details=dict(iqa_result.details or {}),
        original_gray=original_gray,
        radiomic_channels=radiomic_channels,
        models=models_t,
        ensemble_weights=norm_weights,
        verdict=verdict,
        summary_sentences=sentences,
        metadata_version=str(benchmark_meta.get("generated_utc", "unknown")),
        results_git_commit=str(benchmark_meta.get("git_commit", "unknown")),
        split_hashes=dict(benchmark_meta.get("split_hashes", {})),
    )
    assert_case_consistency(case)
    return case


def evaluate_radiograph_case(
    *,
    raw_gray: np.ndarray,
    props: dict[str, Any],
    dicom_meta: dict[str, Any] | None,
    loaded_models: list[
        tuple[ApproachModelSpec, nn.Module, dict[str, Any], dict[str, Any]]
    ],
    iqa_result: Any,
    radiomic_channels: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    user_known_label: str = "Unknown",
    ensemble_cutoff: float = 0.45,
    pa_orientation: bool = True,
    run_occlusion: bool = True,
    use_validation_cutoffs: bool = True,
    global_cutoff: float = 0.45,
    progress_cb: Callable[[str, float], None] | None = None,
) -> CaseResult:
    """Run full parity inference, XAI, and provenance evaluation."""
    prov, split_map = build_provenance_info(
        raw_gray,
        props,
        dicom_meta,
        user_known_label=user_known_label,
        pa_orientation=pa_orientation,
    )
    bmeta = (
        load_benchmark_metadata(BENCHMARK_METADATA_PATH)
        if BENCHMARK_METADATA_PATH.is_file()
        else {}
    )
    model_results: list[ModelCaseResult] = []
    n_tot = max(1, len(loaded_models))
    for i, (spec, model, metrics, cfg_json) in enumerate(loaded_models):
        if progress_cb is not None:
            progress_cb(
                f"Evaluating {spec.short_title} (inference, Grad-CAM, "
                "and occlusion)...",
                i / n_tot,
            )
        thr_ov = None if use_validation_cutoffs else global_cutoff
        res = evaluate_single_model_case(
            spec=spec,
            model=model,
            metrics=metrics,
            cfg_json=cfg_json,
            raw_gray=raw_gray,
            provenance=prov,
            split_in_model=split_map.get(spec.key, "none"),
            benchmark_meta=bmeta,
            device=device,
            pa_orientation=pa_orientation,
            run_occlusion=run_occlusion,
            threshold_override=thr_ov,
        )
        model_results.append(res)
    if progress_cb is not None:
        progress_cb("Assembling verified consensus report...", 0.95)
    return assemble_case_result(
        provenance=prov,
        iqa_result=iqa_result,
        original_gray=raw_gray,
        radiomic_channels=radiomic_channels,
        models=model_results,
        ensemble_cutoff=ensemble_cutoff,
        benchmark_meta=bmeta,
    )
