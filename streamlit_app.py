"""Pulmonary Tuberculosis Clinical Research & Radiography Platform (Streamlit).

Interactive medical-imaging workstation combining real-time thoracic radiograph
triage, Grad-CAM anatomical quadrant explainability, automated radiograph
image quality assurance (IQA), 3-channel radiomic decomposition, and the live
173-run Multi-Approach Benchmarking Registry across Approaches 1-5.

Run with ``streamlit run streamlit_app.py`` from the repository root.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

TITLE = "TB-Bench Clinical Research & Thoracic Imaging Workstation"
DISCLAIMER = (
    "RESEARCH PROTOTYPE ONLY - NOT FOR INDEPENDENT CLINICAL DIAGNOSIS. "
    "This platform supports medical-imaging research, domain-generalization "
    "benchmarking, and computer-aided triage (CADt) analysis aligned with "
    "WHO CAD guidance. It is not cleared as a medical device and does not "
    "replace radiological review, sputum microscopy, or molecular testing."
)
SUPPORTED_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "dcm"]
MAX_UPLOAD_MB = 25
MAX_PIXELS = 100_000_000
CLASS_LABELS = ("Normal", "TB")
WEIGHT_FILES = ("best_model.pt", "final_model.pt", "model.pt")

ENSEMBLE_NAME = "SOTA Heterogeneous Ensemble (DINOv2 + ConvNeXt + DINOv2-Base)"

ENSEMBLE_CANDIDATE_WEIGHTS: dict[str, tuple[str, float, str]] = {
    "convnext": (
        "convnext_multisite",
        0.41,
        "ConvNeXt-Tiny (Modern 7x7 Depthwise CNN)",
    ),
    "dinov2_large": (
        "dinov2_large_multisite",
        0.38,
        "DINOv2 ViT-Large (Self-Supervised Foundation)",
    ),
    "dinov2_top4": (
        "dinov2_multisite_top4",
        0.21,
        "DINOv2 ViT-Small (Top-4 Transformer Blocks)",
    ),
}

CLINICAL_PRESETS: dict[str, float | None] = {
    "SOTA Optimal (tau=0.59)": 0.59,
    "WHO TPP Triage (tau=0.52)": 0.52,
    "Balanced Operating Point (tau=0.55)": 0.55,
    "Standard (tau=0.50)": 0.50,
    "Custom Threshold": None,
}

SAMPLE_CASES: dict[str, tuple[str | None, str]] = {
    "None (Use file upload)": (None, "All"),
    "NIH Normal Case 1 (00000005_000)": (
        "data/processed_multisite/test/Normal/00000005_000.png",
        "NIH Clinical Center (USA)",
    ),
    "NIH Normal Case 2 (00000040_000)": (
        "data/processed_multisite/test/Normal/00000040_000.png",
        "NIH Clinical Center (USA)",
    ),
    "Shenzhen Normal Case (CHNCXR_0004_0)": (
        "data/processed_multisite/test/Normal/CHNCXR_0004_0.png",
        "Shenzhen No. 3 Hospital (China)",
    ),
    "Shenzhen Confirmed TB 1 (CHNCXR_0328_1)": (
        "data/processed_multisite/test/TB/CHNCXR_0328_1.png",
        "Shenzhen No. 3 Hospital (China)",
    ),
    "Shenzhen Confirmed TB 2 (CHNCXR_0330_1)": (
        "data/processed_multisite/test/TB/CHNCXR_0330_1.png",
        "Shenzhen No. 3 Hospital (China)",
    ),
    "Shenzhen Apical Cavitary TB (CHNCXR_0340_1)": (
        "data/processed_multisite/test/TB/CHNCXR_0340_1.png",
        "Shenzhen No. 3 Hospital (China)",
    ),
    "Montgomery Normal Case (MCUCXR_0008_0)": (
        "data/processed_multisite/test/Normal/MCUCXR_0008_0.png",
        "Montgomery County (USA)",
    ),
    "Montgomery Confirmed TB 1 (MCUCXR_0104_1)": (
        "data/processed_multisite/test/TB/MCUCXR_0104_1.png",
        "Montgomery County (USA)",
    ),
    "Montgomery Advanced TB 2 (MCUCXR_0383_1)": (
        "data/processed_multisite/test/TB/MCUCXR_0383_1.png",
        "Montgomery County (USA)",
    ),
}

APPROACH_INFO: dict[str, dict[str, str]] = {
    "a1_pooled": {
        "title": "Approach 1: Pooled Multi-Source Upper Bound",
        "hypothesis": (
            "Quantifies in-distribution upper-bound discrimination when "
            "hospital sources share patient-grouped 70/15/15 splits."
        ),
        "methods": (
            "ConvNeXt-Tiny, DINOv2-Small/Base, Swin-Tiny, XRV DenseNet121; "
            "Optuna val-only HPO; 5-seed s42-s46 and TTA."
        ),
    },
    "a2_loso": {
        "title": "Approach 2: Leave-One-Source-Out (LOSO) Domain Adaptation",
        "hypothesis": (
            "Measures true unseen-hospital generalization by holding out an "
            "entire site (Shenzhen, Montgomery, or NIH)."
        ),
        "methods": (
            "Baseline ERM, CLAHE+Scanner, Intensity Std, DANN (GRL), "
            "GroupDRO, StyleRand (MixStyle), BN-Adapt, Linear Probe."
        ),
    },
    "a3_foundation": {
        "title": "Approach 3: Chest X-Ray & Biomedical Foundation Models",
        "hypothesis": (
            "Tests zero-shot VLMs, linear probes, and fine-tuning across "
            "medical encoders with explicit contamination disclosure."
        ),
        "methods": (
            "BiomedCLIP (zero-shot/probe/last2/full), XRV CheX/PC/All "
            "(All flagged CONTAM:nih), DINOv2-S, CLIP ViT-B-32, 2D UMAP."
        ),
    },
    "a4_privileged": {
        "title": "Approach 4: Privileged Structured Clinical Supervision",
        "hypothesis": (
            "Tests training-time auxiliary alignment to non-leaking age/sex "
            "fields with strictly image-only test inference (N=800)."
        ),
        "methods": (
            "XRV DenseNet121-CheX text alignment; LEAKY_TOKENS exclusion "
            "of findings; zero-text predict_image_only()."
        ),
    },
    "a5_ensemble": {
        "title": "Approach 5: Ensembles, Stacking & Embedding GBDT",
        "hypothesis": (
            "Evaluates E1-E6 combiners built from saved predictions.csv and "
            "uncontaminated feature caches via paired bootstrap."
        ),
        "methods": (
            "E1 Simple, E2 Val-Weighted, E3 Rank, E4 Logistic Stacking, "
            "E5 Clean Embedding XGBoost, E6 Diverse-Technique Blend."
        ),
    },
}

CAM_COLORMAPS: dict[str, int] = {
    "Jet (Standard Radiology Thermal)": cv2.COLORMAP_JET,
    "Inferno (Perceptually Uniform)": cv2.COLORMAP_INFERNO,
    "Turbo (High Dynamic Detail)": cv2.COLORMAP_TURBO,
}


class DashboardError(Exception):
    """An error with a message safe to show to the user."""


@dataclass(frozen=True)
class Prediction:
    """Result of one inference run."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    tb_probability: float
    threshold: float
    model_breakdown: dict[str, float] | None = None
    channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    active_weights: dict[str, float] | None = None


# ----------------------------------------------------------------------------
# Paths, registry loaders, and model discovery
# ----------------------------------------------------------------------------


def models_root() -> Path:
    """Folder holding trained model directories."""
    override = os.environ.get("TB_MODELS_DIR")
    return Path(override).expanduser() if override else APP_DIR / "models"


def reports_root() -> Path:
    """Folder holding per-run evaluation reports."""
    override = os.environ.get("TB_REPORTS_DIR")
    return Path(override).expanduser() if override else APP_DIR / "reports"


def results_root() -> Path:
    """Folder holding canonical Section 14 benchmark results."""
    override = os.environ.get("TB_RESULTS_DIR")
    return Path(override).expanduser() if override else APP_DIR / "results"


def _has_weights(path: Path) -> bool:
    return path.is_dir() and any(
        (path / name).is_file()
        for name in (*WEIGHT_FILES, "model.safetensors")
    )


def discover_models(root: Path) -> list[str]:
    """Names of directories under root containing model weights."""
    models: list[str] = [ENSEMBLE_NAME]
    if root.is_dir():
        models.extend(
            sorted(p.name for p in root.iterdir() if _has_weights(p))
        )
    return models


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data(ttl=60, show_spinner=False)
def load_results_bundle(root_str: str) -> dict[str, Any]:
    """Load results_index.json plus optional per-approach summaries."""
    root = Path(root_str)
    idx = _read_json(root / "results_index.json") or {
        "runs": [],
        "errors": [],
        "statuses": [],
        "splits": [],
        "summaries": {},
        "run_details": {},
    }
    summaries = idx.get("summaries") or {}
    if not summaries:
        summaries = {
            "a1_summary": _read_json(root / "a1_pooled" / "summary.json"),
            "optuna_studies": _read_json(
                root / "a1_pooled" / "optuna_studies.json"
            ),
            "a2_summary": _read_json(root / "a2_loso" / "summary.json"),
            "a3_summary": _read_json(root / "a3_foundation" / "summary.json"),
            "umap_embeddings": _read_json(
                root / "a3_foundation" / "umap_embeddings.json"
            ),
            "a4_summary": _read_json(root / "a4_privileged" / "summary.json"),
            "a5_summary": _read_json(root / "a5_ensemble" / "summary.json"),
        }
    return {"index": idx, "summaries": summaries}


# ----------------------------------------------------------------------------
# Cached compute device and model checkpoints
# ----------------------------------------------------------------------------


@st.cache_resource
def get_device() -> torch.device:
    """Return compute device: cuda if visible, otherwise cpu."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Loading model checkpoint...")
def load_single_model(model_name: str) -> Any:
    """Load a model directory from disk into memory."""
    from tb_detection_model.models.predict_model import _load_from_directory

    path = models_root() / model_name
    device = get_device()
    model = _load_from_directory(path, model_name, device).to(device)
    model.eval()
    return model


@st.cache_resource(show_spinner="Loading SOTA Ensemble models...")
def load_ensemble_models() -> dict[str, Any]:
    """Load the models comprising the SOTA heterogeneous ensemble."""
    models: dict[str, Any] = {}
    for key, (folder, _w, _desc) in ENSEMBLE_CANDIDATE_WEIGHTS.items():
        path = models_root() / folder
        if _has_weights(path):
            try:
                models[key] = load_single_model(folder)
            except Exception:
                pass
    return models


# ----------------------------------------------------------------------------
# Preprocessing, quality assurance, inference, and Grad-CAM explainability
# ----------------------------------------------------------------------------


def prepare_3channel_tensor(
    gray: np.ndarray, target_size: tuple[int, int] = (518, 518)
) -> tuple[torch.Tensor, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build synchronized 3-channel radiomic tensor and display maps."""
    from tb_detection_model.data.make_dataset import (
        compute_high_pass_residual,
        generate_lung_mask,
        normalize_xray,
    )

    if gray.shape != target_size:
        h, w = target_size
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)

    mask = generate_lung_mask(gray)
    lung_isolated = cv2.bitwise_and(gray, gray, mask=mask)
    edge_map = compute_high_pass_residual(gray)

    ch0 = normalize_xray(gray)
    ch1 = normalize_xray(lung_isolated)
    ch1[mask == 0] = 0.0
    ch2 = normalize_xray(edge_map)

    tensor_3ch = (
        torch.from_numpy(np.stack([ch0, ch1, ch2], axis=0))
        .unsqueeze(0)
        .float()
    )
    return tensor_3ch, (gray, lung_isolated, edge_map)


def run_ensemble_inference(
    tensor_3ch: torch.Tensor,
    models: dict[str, Any],
    device: torch.device,
    threshold: float,
) -> Prediction:
    """Execute weighted heterogeneous ensemble with dual-view TTA."""
    from tb_detection_model.models.predict_model import LABEL_TO_ID

    tensor_3ch = tensor_3ch.to(device)
    tensor_flip = torch.flip(tensor_3ch, dims=[3])

    weights = {k: meta[1] for k, meta in ENSEMBLE_CANDIDATE_WEIGHTS.items()}
    active_weights: dict[str, float] = {}
    total_w = 0.0
    for k, w in weights.items():
        if k in models:
            active_weights[k] = w
            total_w += w
    if total_w > 0:
        active_weights = {k: v / total_w for k, v in active_weights.items()}

    probs_dict: dict[str, float] = {}
    p_tb_combined = 0.0

    with torch.no_grad():
        for key, m in models.items():
            if key not in active_weights:
                continue
            logits_orig = m(pixel_values=tensor_3ch).logits
            logits_flip = m(pixel_values=tensor_flip).logits
            out_orig = torch.softmax(logits_orig, dim=1)[:, LABEL_TO_ID["TB"]]
            out_flip = torch.softmax(logits_flip, dim=1)[:, LABEL_TO_ID["TB"]]
            p_tb = float(0.5 * (out_orig + out_flip).item())
            probs_dict[key] = p_tb
            p_tb_combined += active_weights[key] * p_tb

    label = "TB" if p_tb_combined >= threshold else "Normal"
    confidence = p_tb_combined if label == "TB" else float(1.0 - p_tb_combined)
    return Prediction(
        label=label,
        confidence=confidence,
        probabilities={
            "Normal": float(1.0 - p_tb_combined),
            "TB": float(p_tb_combined),
        },
        tb_probability=float(p_tb_combined),
        threshold=threshold,
        model_breakdown=probs_dict,
        active_weights=active_weights,
    )


def run_single_inference(
    tensor_3ch: torch.Tensor,
    model: Any,
    device: torch.device,
    threshold: float,
) -> Prediction:
    """Execute single model inference with dual-view TTA."""
    from tb_detection_model.models.predict_model import LABEL_TO_ID

    tensor_3ch = tensor_3ch.to(device)
    tensor_flip = torch.flip(tensor_3ch, dims=[3])

    with torch.no_grad():
        out_orig = torch.softmax(model(pixel_values=tensor_3ch).logits, dim=1)[
            :, LABEL_TO_ID["TB"]
        ]
        out_flip = torch.softmax(
            model(pixel_values=tensor_flip).logits, dim=1
        )[:, LABEL_TO_ID["TB"]]
        p_tb = float(0.5 * (out_orig + out_flip).item())

    label = "TB" if p_tb >= threshold else "Normal"
    confidence = p_tb if label == "TB" else float(1.0 - p_tb)
    return Prediction(
        label=label,
        confidence=confidence,
        probabilities={"Normal": float(1.0 - p_tb), "TB": p_tb},
        tb_probability=p_tb,
        threshold=threshold,
    )


def _assess_radiograph_iqa(gray: np.ndarray) -> Any:
    """Run automated thoracic image quality assessment."""
    from tb_detection.core.data.quality_check import check_image_quality

    return check_image_quality(gray)


def _decode_uploaded_radiograph(
    filename: str, raw_bytes: bytes
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Decode PNG/JPG/TIFF or DICOM radiograph into 2D uint8 grayscale."""
    if filename.lower().endswith(".dcm"):
        from tb_detection.core.data.dicom_handler import read_dicom_file

        img_np, meta = read_dicom_file(BytesIO(raw_bytes))
        return img_np, meta

    with Image.open(BytesIO(raw_bytes)) as pil:
        pil.verify()
    gray = cv2.imdecode(
        np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_GRAYSCALE
    )
    if gray is None:
        raise ValueError("Unable to decode pixel matrix from file.")
    return gray, None


def _compute_saliency(
    target_model: Any,
    tensor_3ch: torch.Tensor,
    alpha: float,
    colormap_code: int,
) -> Any | None:
    """Compute anatomical Grad-CAM overlay safely."""
    from tb_detection.core.eval.explainability import generate_cam_overlay

    try:
        return generate_cam_overlay(
            target_model,
            tensor_3ch,
            target_class=1,
            alpha=alpha,
            colormap=colormap_code,
        )
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Medical-grade UI styling
# ----------------------------------------------------------------------------

STYLE = """
<style>
.stApp {
  background-color: #f6f8fb;
  color: #0f172a;
}
.block-container {
  padding-top: 1.35rem;
  padding-bottom: 3rem;
  max-width: 1380px;
}
.clinical-masthead {
  background: linear-gradient(135deg, #0b2239 0%, #14385c 100%);
  color: #f8fafc;
  padding: 1.25rem 1.5rem;
  border-radius: 10px;
  border-bottom: 4px solid #0284c7;
  margin-bottom: 1rem;
}
.clinical-masthead .kicker {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #7dd3fc;
}
.clinical-masthead h1 {
  margin: 0.15rem 0 0.25rem 0;
  font-size: 1.65rem;
  font-weight: 700;
  color: #ffffff;
}
.clinical-masthead .sub {
  margin: 0;
  font-size: 0.88rem;
  color: #cbd5e1;
}
.alert-strip {
  background: #fffbeb;
  border: 1px solid #f59e0b;
  border-left: 5px solid #b45309;
  color: #78350f;
  padding: 0.65rem 1rem;
  border-radius: 6px;
  font-size: 0.84rem;
  margin-bottom: 1rem;
}
.workstation-card {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  padding: 1rem 1.15rem;
  margin-bottom: 0.85rem;
}
.workstation-card h4 {
  margin: 0 0 0.45rem 0;
  color: #0f2942;
  font-size: 0.98rem;
}
.iqa-strip {
  padding: 0.55rem 0.85rem;
  border-radius: 6px;
  font-size: 0.84rem;
  margin: 0.5rem 0;
  border: 1px solid #cbd5e1;
}
.iqa-strip.ok {
  background: #ecfdf5;
  border-color: #6ee7b7;
  color: #065f46;
}
.iqa-strip.warn {
  background: #fff7ed;
  border-color: #fdba74;
  color: #9a3412;
}
.tb-result {
  border-radius: 8px;
  padding: 1.15rem 1.35rem;
  margin-bottom: 0.9rem;
  border: 1px solid #cbd5e1;
  font-variant-numeric: tabular-nums;
}
.tb-result.tb {
  background-color: #fef2f2;
  border-color: #fca5a5;
  border-left: 5px solid #991b1b;
}
.tb-result.normal {
  background-color: #f0fdf4;
  border-color: #86efac;
  border-left: 5px solid #0f766e;
}
.tb-result .k {
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #475569;
}
.tb-result .v {
  font-size: 2.05rem;
  font-weight: 750;
  line-height: 1.2;
  margin-top: 0.2rem;
}
.tb-result.tb .v { color: #991b1b; }
.tb-result.normal .v { color: #0f766e; }
.tb-result .sub {
  font-size: 0.88rem;
  color: #334155;
  margin-top: 0.25rem;
}
</style>
"""


# ----------------------------------------------------------------------------
# Sidebar & Clinical Radiograph Panels
# ----------------------------------------------------------------------------


def render_sidebar() -> tuple[str, float, bool, str | None]:
    """Render sidebar controls and return configuration tuple."""
    st.sidebar.markdown("### Acquisition & Model Parameters")
    models = discover_models(models_root())
    selected_model = st.sidebar.selectbox(
        "Detection Model / Ensemble",
        models,
        index=0,
        help="Select single backbone or multi-architecture TTA ensemble.",
    )

    st.sidebar.markdown("### Clinical Operating Point (WHO TPP)")
    preset_choice = st.sidebar.selectbox(
        "Operating Mode Preset",
        list(CLINICAL_PRESETS.keys()),
        index=0,
        help="Calibrated decision thresholds for triage vs confirmatory use.",
    )

    preset_tau = CLINICAL_PRESETS[preset_choice]
    slider_val = preset_tau if preset_tau is not None else 0.50
    threshold = st.sidebar.slider(
        "Decision Threshold (tau)",
        0.05,
        0.95,
        float(slider_val),
        0.01,
        help="Calibrated TB probability >= tau triggers positive triage.",
    )

    skip_prep = st.sidebar.checkbox(
        "Input is already cropped & CLAHE normalized (518x518)",
        value=False,
        help="Disable to run automatic thorax ROI crop and CLAHE first.",
    )

    st.sidebar.markdown("### Verified Cohort Sample Selector")
    cohort_filter = st.sidebar.selectbox(
        "Filter Hospital Cohort",
        [
            "All Hospitals",
            "NIH Clinical Center (USA)",
            "Shenzhen No. 3 Hospital (China)",
            "Montgomery County (USA)",
        ],
        index=0,
        help="Filter held-out sample radiographs by source institution.",
    )

    filtered_cases = {
        name: val[0]
        for name, val in SAMPLE_CASES.items()
        if cohort_filter == "All Hospitals"
        or val[1] == cohort_filter
        or val[0] is None
    }

    sample_key = st.sidebar.selectbox(
        "Select Verified Benchmark Radiograph",
        list(filtered_cases.keys()),
        index=0,
        help="Select a cohort radiograph or choose None to upload a scan.",
    )
    sample_path = filtered_cases[sample_key]

    st.sidebar.divider()
    dev_name = get_device().type.upper()
    st.sidebar.caption(
        f"Runtime: `{dev_name}` | Tensor: `3x518x518` | View TTA: `2x`"
    )
    st.sidebar.warning(DISCLAIMER)

    return selected_model, threshold, skip_prep, sample_path


def render_prediction_card(pred: Prediction) -> None:
    """Display the primary classification result card and breakdown."""
    css = "tb" if pred.label == "TB" else "normal"
    sub = (
        "Presumptive Radiographic Tuberculosis Finding "
        "(Refer for Confirmatory Assay)"
        if pred.label == "TB"
        else "No Active Radiographic Tuberculosis Finding Above Threshold"
    )
    margin = pred.tb_probability - pred.threshold

    st.markdown(
        f'<div class="tb-result {css}">'
        f'<div class="k">Automated Triage Assessment</div>'
        f'<div class="v">{pred.label} ({pred.confidence:.1%})</div>'
        f'<div class="sub">{sub}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Triage Output", pred.label)
    col2.metric("P(TB)", f"{pred.tb_probability:.2%}")
    col3.metric("Operating tau", f"{pred.threshold:.2f}")
    col4.metric("Margin (P - tau)", f"{margin:+.2%}")

    chart_df = pd.DataFrame(
        {"Probability": [pred.probabilities[c] for c in CLASS_LABELS]},
        index=pd.Index(CLASS_LABELS, name="Class"),
    )
    st.bar_chart(chart_df, y="Probability", height=185)

    if pred.model_breakdown:
        weights_map = pred.active_weights or {
            k: 1.0 / len(pred.model_breakdown) for k in pred.model_breakdown
        }
        rows = []
        for k, prob in pred.model_breakdown.items():
            desc = ENSEMBLE_CANDIDATE_WEIGHTS.get(k, (k, 0.0, k))[2]
            w_val = weights_map.get(k, 0.0)
            rows.append(
                {
                    "Ensemble Member": desc,
                    "Normalized Weight": f"{w_val:.1%}",
                    "Member P(TB) (2x TTA)": f"{prob:.2%}",
                    "Decision at tau": (
                        "TB" if prob >= pred.threshold else "Normal"
                    ),
                }
            )
        with st.expander(
            "Ensemble Member Breakdown & Agreement", expanded=True
        ):
            st.table(pd.DataFrame(rows).set_index("Ensemble Member"))


def render_radiomic_channels(
    channels: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Render the 3-channel input decomposition and channel statistics."""
    ch0, ch1, ch2 = channels
    with st.expander(
        "Radiomic 3-Channel Tensor Decomposition & Pixel Statistics",
        expanded=False,
    ):
        st.caption(
            "Model inputs combine three aligned channels before fixed mean/"
            "std normalization: (0) CLAHE thoracic field, (1) Otsu/segmented "
            "lung parenchyma, and (2) high-pass structural edge residual."
        )
        c1, c2, c3 = st.columns(3)
        c1.image(
            ch0,
            caption="Channel 0: CLAHE Normalized Radiograph",
            use_container_width=True,
        )
        c2.image(
            ch1,
            caption="Channel 1: Isolated Pulmonary Parenchyma",
            use_container_width=True,
        )
        c3.image(
            ch2,
            caption="Channel 2: High-Pass Residual Edge Map",
            use_container_width=True,
        )
        stat_df = pd.DataFrame(
            [
                {
                    "Channel": "Ch0 CLAHE X-Ray",
                    "Mean Intensity": f"{float(ch0.mean()):.1f}",
                    "Std Dev": f"{float(ch0.std()):.1f}",
                    "Non-Zero Coverage": (
                        f"{float(np.mean(ch0 > 0) * 100):.1f}%"
                    ),
                },
                {
                    "Channel": "Ch1 Lung Parenchyma",
                    "Mean Intensity": f"{float(ch1.mean()):.1f}",
                    "Std Dev": f"{float(ch1.std()):.1f}",
                    "Non-Zero Coverage": (
                        f"{float(np.mean(ch1 > 0) * 100):.1f}%"
                    ),
                },
                {
                    "Channel": "Ch2 Edge Residual",
                    "Mean Intensity": f"{float(ch2.mean()):.1f}",
                    "Std Dev": f"{float(ch2.std()):.1f}",
                    "Non-Zero Coverage": (
                        f"{float(np.mean(ch2 > 0) * 100):.1f}%"
                    ),
                },
            ]
        ).set_index("Channel")
        st.table(stat_df)


def _render_iqa_panel(iqa_res: Any, dicom_meta: dict[str, Any] | None) -> None:
    """Display automated radiograph quality assurance measurements."""
    css = "ok" if iqa_res.passed else "warn"
    status_lbl = (
        "IQA PASS" if iqa_res.passed else f"IQA FLAG ({iqa_res.error_code})"
    )
    st.markdown(
        f'<div class="iqa-strip {css}">'
        f"<strong>{status_lbl}:</strong> {iqa_res.message}"
        f"</div>",
        unsafe_allow_html=True,
    )
    det = iqa_res.details or {}
    if det:
        qcols = st.columns(4)
        qcols[0].metric(
            "Contrast Std", f"{float(det.get('contrast_std', 0.0)):.1f}"
        )
        qcols[1].metric(
            "Dynamic Range", f"{float(det.get('dynamic_range', 0.0)):.1f}"
        )
        qcols[2].metric(
            "Aspect Ratio", f"{float(det.get('aspect_ratio', 0.0)):.2f}"
        )
        qcols[3].metric(
            "Lung Coverage", f"{float(det.get('lung_coverage', 0.0)):.1%}"
        )
    if dicom_meta:
        with st.expander("DICOM Clinical Header Tags", expanded=False):
            st.json(dicom_meta)


def _render_xai_panel(
    cam_result: Any, cam_backbone_label: str, ch0_gray: np.ndarray
) -> None:
    """Render side-by-side Grad-CAM localization and anatomical quadrant."""
    if cam_result is None:
        st.info(
            "Grad-CAM layer mapping is unavailable for this checkpoint; "
            "prediction and 3-channel radiomic decomposition remain active."
        )
        return

    meta = cam_result.metadata
    st.markdown(f"#### Anatomical Grad-CAM Saliency ({cam_backbone_label})")
    c1, c2 = st.columns(2)
    c1.image(
        ch0_gray,
        caption="Normalized Input Radiograph (518x518)",
        use_container_width=True,
    )
    c2.image(
        cam_result.overlay,
        caption=(
            f"Peak Zone: {meta.get('quadrant_code', 'N/A')} - "
            f"{meta.get('anatomical_quadrant', '')}"
        ),
        use_container_width=True,
    )

    quads = meta.get("quadrant_energies", {})
    qdf = pd.DataFrame(
        [
            {"Thoracic Zone": k, "Mean Grad-CAM Activation": v}
            for k, v in quads.items()
        ]
    ).set_index("Thoracic Zone")

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Peak Quadrant", str(meta.get("quadrant_code", "N/A")))
    mc2.metric("Dominant Lung Field", str(meta.get("lung_field", "N/A")))
    mc3.metric("Max Saliency", f"{float(meta.get('max_activation', 0.0)):.3f}")
    st.bar_chart(qdf, y="Mean Grad-CAM Activation", height=175)
    st.caption(
        "Radiological convention: RUZ/RLZ lie on viewer left (patient right), "
        "LUZ/LLZ on viewer right (patient left). Post-primary tuberculosis "
        "classically predominates in apical upper zones (RUZ/LUZ)."
    )


# ----------------------------------------------------------------------------
# Live 173-Run Research & Benchmark Workspaces
# ----------------------------------------------------------------------------


def _run_scheme(r: dict[str, Any]) -> str:
    return str(r.get("scheme") or r.get("split", {}).get("scheme", ""))


def _is_run_contaminated(r: dict[str, Any]) -> bool:
    c = set(r.get("flags", {}).get("contaminated_sources", []))
    ts = set(r.get("test_sources", []) or r.get("per_source", {}).keys())
    return bool(c & ts)


def _render_benchmark_kpis(
    runs: list[dict[str, Any]],
    errors: list[Any],
    sums: dict[str, Any],
) -> None:
    pooled_runs = sorted(
        [r for r in runs if _run_scheme(r).startswith("pooled")],
        key=lambda r: float(r["overall"]["roc_auc"]["value"]),
        reverse=True,
    )
    clean_loso = sorted(
        [
            r
            for r in runs
            if _run_scheme(r).startswith("loso_")
            and not _is_run_contaminated(r)
        ],
        key=lambda r: float(r["overall"]["roc_auc"]["value"]),
        reverse=True,
    )
    a2_sum = sums.get("a2_summary") or {}

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Validated Runs", f"{len(runs)}", f"Errors: {len(errors)}")
    if pooled_runs:
        bp = pooled_runs[0]
        bp_auc = bp["overall"]["roc_auc"]["value"]
        k2.metric(
            "Best Pooled Upper Bound",
            f"{bp['overall']['accuracy']['value']:.2%}",
            f"{bp['run_id']} (AUC {bp_auc:.4f})",
        )
    if clean_loso:
        bc = clean_loso[0]
        bc_auc = bc["overall"]["roc_auc"]["value"]
        k3.metric(
            "Best Clean Unseen LOSO",
            f"{bc['overall']['accuracy']['value']:.2%}",
            f"{bc['run_id']} (AUC {bc_auc:.4f})",
        )
    ws = a2_sum.get("best_worst_source_acc")
    k4.metric(
        "A2 Worst-Source DA Best",
        f"{float(ws):.2%}" if ws is not None else "N/A",
        str(a2_sum.get("best_worst_source_combo", "a2_loso")),
    )


def _render_approach_comparison_and_hpo(
    runs: list[dict[str, Any]], sums: dict[str, Any]
) -> None:
    comp_rows = []
    for app_key, info in APPROACH_INFO.items():
        sub = sorted(
            [r for r in runs if r.get("approach") == app_key],
            key=lambda r: float(r["overall"]["roc_auc"]["value"]),
            reverse=True,
        )
        if not sub:
            continue
        top = sub[0]
        loso_clean = [
            r
            for r in sub
            if _run_scheme(r).startswith("loso_")
            and not _is_run_contaminated(r)
        ]
        loso_top = loso_clean[0] if loso_clean else None
        comp_rows.append(
            {
                "Approach": info["title"],
                "Runs": len(sub),
                "Top Run ID": top["run_id"],
                "Split Scheme": _run_scheme(top),
                "Top Accuracy": f"{top['overall']['accuracy']['value']:.2%}",
                "Top ROC-AUC": f"{top['overall']['roc_auc']['value']:.4f}",
                "Best Clean LOSO AUC": (
                    f"{loso_top['overall']['roc_auc']['value']:.4f}"
                    if loso_top
                    else "N/A"
                ),
            }
        )
    st.table(pd.DataFrame(comp_rows).set_index("Approach"))

    optuna = sums.get("optuna_studies") or {}
    seed_agg = (sums.get("a1_summary") or {}).get("seed_aggregates") or {}
    if optuna or seed_agg:
        col_opt, col_seed = st.columns(2)
        if optuna:
            with col_opt:
                st.markdown("#### Approach 1: Validation-Only Optuna HPO")
                orows = [
                    {
                        "Backbone": v.get("model_name", k),
                        "Trials": (
                            f"{v.get('n_trials')} x "
                            f"{v.get('max_epochs_per_trial')} ep"
                        ),
                        "Val ROC-AUC": (
                            f"{float(v.get('best_val_auc', 0.0)):.4f}"
                        ),
                        "Guard": str(v.get("evaluation_split", "val_only")),
                    }
                    for k, v in optuna.items()
                ]
                st.table(pd.DataFrame(orows).set_index("Backbone"))
        if seed_agg:
            with col_seed:
                st.markdown("#### Approach 1: 5-Seed Stability (s42-s46)")
                srows = [
                    {
                        "Configuration": k,
                        "Seeds": v.get("n_seeds", 0),
                        "Acc (Mean +/- Std)": (
                            f"{float(v['acc_mean']):.2%} \u00b1 "
                            f"{float(v['acc_std']):.2%}"
                        ),
                    }
                    for k, v in seed_agg.items()
                ]
                st.table(pd.DataFrame(srows).set_index("Configuration"))


def _render_all_runs_explorer(runs: list[dict[str, Any]]) -> None:
    st.markdown("### Filterable 173-Run Registry")
    f1, f2, f3 = st.columns(3)
    app_filter = f1.selectbox(
        "Filter Approach",
        ["All"] + list(APPROACH_INFO.keys()),
        index=0,
        key="bench_app_flt",
    )
    schemes = sorted({_run_scheme(r) for r in runs if _run_scheme(r)})
    sch_filter = f2.selectbox(
        "Filter Split Scheme", ["All"] + schemes, index=0, key="bench_sch_flt"
    )
    clean_only = f3.checkbox(
        "Exclude Contaminated Runs (CONTAM:nih)", value=False
    )

    table_rows = []
    for r in runs:
        if app_filter != "All" and r.get("approach") != app_filter:
            continue
        if sch_filter != "All" and _run_scheme(r) != sch_filter:
            continue
        if clean_only and _is_run_contaminated(r):
            continue
        ov = r["overall"]
        ps_text = ", ".join(
            f"{k}:{v['accuracy']['value']:.1%}"
            for k, v in sorted(r.get("per_source", {}).items())
        )
        table_rows.append(
            {
                "Run ID": r["run_id"],
                "Approach": r["approach"],
                "Model": r["model"],
                "Scheme": _run_scheme(r),
                "Accuracy": round(float(ov["accuracy"]["value"]), 4),
                "Bal Acc": round(float(ov["balanced_accuracy"]["value"]), 4),
                "ROC-AUC": round(float(ov["roc_auc"]["value"]), 4),
                "Sensitivity": round(float(ov["sensitivity"]["value"]), 4),
                "Specificity": round(float(ov["specificity"]["value"]), 4),
                "MCC": round(float(ov["mcc"]["value"]), 4),
                "Per-Source Acc": ps_text,
                "Contam": ",".join(
                    r.get("flags", {}).get("contaminated_sources", [])
                )
                or "clean",
            }
        )
    df_all = pd.DataFrame(table_rows).sort_values("ROC-AUC", ascending=False)
    st.dataframe(df_all, use_container_width=True, height=360)


def render_benchmark_workspace(bundle: dict[str, Any]) -> None:
    """Render live five-approach benchmark summary across validated runs."""
    idx = bundle["index"]
    runs: list[dict[str, Any]] = idx.get("runs", [])
    sums = bundle["summaries"]

    st.subheader("Multi-Approach Experimental Registry (Live Results Index)")
    if not runs:
        st.warning(
            "No results/results_index.json entries found. Run `tb dashboard "
            "build` to populate the validated benchmark registry."
        )
        return

    _render_benchmark_kpis(runs, idx.get("errors", []), sums)
    st.info(
        "Pooled multi-source splits (>95% acc) conflate patient/disease "
        "signals with institutional acquisition (nih.zip pairs NIH Normal "
        "with Belarus TB across 89.7% of scans). Approaches 2-5 quantify "
        "true unseen-hospital generalization under zero-leakage LOSO."
    )
    _render_approach_comparison_and_hpo(runs, sums)
    _render_all_runs_explorer(runs)


def render_domain_and_foundation_workspace(bundle: dict[str, Any]) -> None:
    """Render Approaches 2, 3, 4, and 5 analytical deep dives."""
    sums = bundle["summaries"]
    sub_a2, sub_a3, sub_a4, sub_a5 = st.tabs(
        [
            "Approach 2: LOSO Matrix",
            "Approach 3: UMAP & Foundation VLMs",
            "Approach 4: Privileged Text",
            "Approach 5: Ensembles & Diversity",
        ]
    )

    with sub_a2:
        _render_a2_tab(sums)
    with sub_a3:
        _render_a3_tab(sums)
    with sub_a4:
        _render_a4_tab(sums)
    with sub_a5:
        _render_a5_tab(sums)


def _render_a2_tab(sums: dict[str, Any]) -> None:
    st.markdown("### Approach 2: Leave-One-Source-Out & Domain Adaptation")
    a2s = sums.get("a2_summary") or {}
    tech_sum = a2s.get("technique_summary") or {}
    if tech_sum:
        rows = []
        for combo, obj in sorted(
            tech_sum.items(),
            key=lambda kv: float(kv[1].get("worst_source_acc") or 0.0),
            reverse=True,
        ):
            rots = obj.get("rotations", {})
            nih_val = "N/A"
            if "nih" in rots:
                tag = " [CONTAM]" if combo.startswith("xrv_dn121") else ""
                nih_val = f"{rots['nih']:.2%}{tag}"
            ws_v = float(obj.get("worst_source_acc", 0.0))
            m_v = float(obj.get("mean_acc", 0.0))
            rows.append(
                {
                    "Backbone + Technique": combo,
                    "Shenzhen (n=662)": (
                        f"{rots['shenzhen']:.2%}"
                        if "shenzhen" in rots
                        else "N/A"
                    ),
                    "Montgomery (n=138)": (
                        f"{rots['montgomery']:.2%}"
                        if "montgomery" in rots
                        else "N/A"
                    ),
                    "NIH (n=7,000)": nih_val,
                    "Worst-Source Acc": f"{ws_v:.2%}",
                    "Mean Acc": f"{m_v:.2%}",
                }
            )
        st.table(pd.DataFrame(rows).set_index("Backbone + Technique"))
    else:
        st.info("No Approach 2 summary loaded.")
    st.caption(
        f"Private rotation: `{a2s.get('private_rotation_status', 'N/A')}`. "
        "All 8 NIH runs on `xrv/densenet121-res224-all` carry `CONTAM:nih`."
    )


def _render_a3_tab(sums: dict[str, Any]) -> None:
    st.markdown("### Approach 3: 2D UMAP Geometry & Zero-Shot VLMs")
    umap = sums.get("umap_embeddings") or {}
    if not umap:
        st.info("No UMAP embedding summaries available.")
        return

    c1, c2 = st.columns(2)
    enc_key = c1.selectbox("Select Encoder", list(umap.keys()), index=0)
    color_mode = c2.radio(
        "Color Scatter By",
        ["Disease Class (TB vs Normal)", "Hospital Source"],
        horizontal=True,
    )
    entry = umap[enc_key]
    pts = entry.get("points", [])
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=130)
    if color_mode.startswith("Disease"):
        for lbl, name, col in ((0, "Normal", "#0284c7"), (1, "TB", "#dc2626")):
            xs = [p["x"] for p in pts if p["label"] == lbl]
            ys = [p["y"] for p in pts if p["label"] == lbl]
            ax.scatter(xs, ys, s=13, alpha=0.72, c=col, label=name)
    else:
        for src, col in (
            ("nih", "#0284c7"),
            ("shenzhen", "#d97706"),
            ("montgomery", "#0f766e"),
        ):
            xs = [p["x"] for p in pts if p["source"] == src]
            ys = [p["y"] for p in pts if p["source"] == src]
            ax.scatter(xs, ys, s=13, alpha=0.72, c=col, label=src.upper())
    dis_sil = entry["silhouette_disease"]
    src_sil = entry["silhouette_source"]
    ax.set_title(
        f"UMAP Geometry: {enc_key} | Disease Sil={dis_sil:.4f} "
        f"| Source Sil={src_sil:.4f}",
        fontsize=10,
    )
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    sil_rows = [
        {
            "Encoder": k,
            "Points": v.get("n_points"),
            "Disease Silhouette": round(
                float(v.get("silhouette_disease", 0.0)), 4
            ),
            "Source Silhouette": round(
                float(v.get("silhouette_source", 0.0)), 4
            ),
        }
        for k, v in umap.items()
    ]
    st.table(pd.DataFrame(sil_rows).set_index("Encoder"))


def _render_a4_tab(sums: dict[str, Any]) -> None:
    st.markdown("### Approach 4: Privileged Structured Metadata Supervision")
    a4s = sums.get("a4_summary") or {}
    covered = ", ".join(a4s.get("covered_sources", ["shenzhen", "montgomery"]))
    excluded = ", ".join(a4s.get("excluded_sources", ["nih"]))
    st.caption(
        f"Covered subset: N={a4s.get('subset_size', 800)} ({covered}). "
        f"Excluded without text imputation: {excluded}. Test inference runs "
        "strictly image-only via `predict_image_only()`."
    )
    comps = a4s.get("comparisons") or []
    if comps:
        crows = [
            {
                "Split Scheme": c["split"],
                "Image-Only Acc": f"{c['without_text_acc']:.2%}",
                "Image-Only AUC": f"{c['without_text_auc']:.4f}",
                "+ Priv Text Acc": f"{c['with_text_acc']:.2%}",
                "+ Priv Text AUC": f"{c['with_text_auc']:.4f}",
                "Delta AUC": f"{c['auc_delta']:+.4f}",
                "95% CI": f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]",
                "Statistically Significant": str(c["significant"]),
            }
            for c in comps
        ]
        st.table(pd.DataFrame(crows).set_index("Split Scheme"))


def _render_a5_tab(sums: dict[str, Any]) -> None:
    st.markdown("### Approach 5: Ensemble Combiners & Paired Bootstrap")
    a5s = sums.get("a5_summary") or {}
    elist = a5s.get("ensembles") or []
    if not elist:
        st.info("No Approach 5 ensemble summary loaded.")
        return

    erows = []
    for e in elist:
        pvs = e.get("paired_vs_best_single") or {}
        ci = pvs.get("ci95")
        delta_s = (
            f"{pvs['auc_delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
            if ci
            else str(pvs.get("note", "E5 Feature GBDT"))
        )
        erows.append(
            {
                "Ensemble ID": e["run_id"],
                "Scheme": e["scheme"],
                "Acc": f"{e['accuracy']:.2%}",
                "ROC-AUC": f"{e['roc_auc']:.4f}",
                "ECE (Raw -> Cal)": (
                    f"{e['ece_before']:.3f} -> {e['ece_after']:.3f}"
                ),
                "AUC Delta vs Best Single": delta_s,
                "Significant": str(pvs.get("significant_improvement", False)),
            }
        )
    st.table(pd.DataFrame(erows).set_index("Ensemble ID"))


def render_calibration_and_error_workspace(bundle: dict[str, Any]) -> None:
    """Render confusion matrix, reliability plot, and top error cases."""
    idx = bundle["index"]
    runs = idx.get("runs", [])
    details = idx.get("run_details") or {}
    st.subheader("Calibration, Threshold Drift & Error Case Audit")
    if not runs:
        st.info("No evaluated runs indexed yet.")
        return

    run_ids = [r["run_id"] for r in runs]
    sel_id = st.selectbox("Select Run to Audit", run_ids, index=0)
    run_meta = next(r for r in runs if r["run_id"] == sel_id)
    det = details.get(sel_id, {})
    m = det.get("metrics") or run_meta
    cal = m.get("calibration") or {}
    dr = m.get("threshold_drift") or {}
    thr = m.get("threshold") or {}
    cm = m.get("overall", {}).get("confusion_matrix", [[0, 0], [0, 0]])
    [[tn, fp], [fn, tp]] = cm

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Val Temperature T", f"{float(cal.get('temperature', 1.0)):.3f}")
    ece_b = float(cal.get("ece_before", 0.0))
    ece_a = float(cal.get("ece_after", 0.0))
    c2.metric("ECE (Raw -> Scaled)", f"{ece_b:.4f} -> {ece_a:.4f}")
    c3.metric(
        "Youden / Sens95",
        f"{float(thr.get('youden', 0.5)):.3f} / "
        f"{float(thr.get('sens95', 0.5)):.3f}",
    )
    vs = float(dr.get("val_sensitivity", 0.0))
    ts = float(dr.get("test_sensitivity", 0.0))
    c4.metric("Sensitivity Drift", f"{vs:.1%} -> {ts:.1%}")

    col_cm, col_cal = st.columns(2)
    with col_cm:
        fig_cm, ax_cm = plt.subplots(figsize=(4.2, 3.4), dpi=130)
        mat = np.array([[tn, fp], [fn, tp]])
        ax_cm.imshow(mat, cmap="Blues")
        lbls = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                txt_col = (
                    "#0f172a" if mat[i, j] < mat.max() * 0.6 else "#ffffff"
                )
                ax_cm.text(
                    j,
                    i,
                    f"{lbls[i][j]}\n{mat[i, j]}",
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontsize=11,
                    fontweight="bold",
                )
        ax_cm.set_xticks([0, 1])
        ax_cm.set_xticklabels(["Pred Normal", "Pred TB"])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_yticklabels(["True Normal", "True TB"])
        ax_cm.set_title("Test Confusion Matrix")
        st.pyplot(fig_cm, use_container_width=True)
        plt.close(fig_cm)

    with col_cal:
        cal_bins = det.get("calibration") or {}
        if cal_bins.get("before") or cal_bins.get("after"):
            fig_rel, ax_rel = plt.subplots(figsize=(4.8, 3.4), dpi=130)
            ax_rel.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect")
            for key, lbl, col in (
                ("before", "Before Scaling", "#d97706"),
                ("after", "After Val Temp Scaling", "#0f766e"),
            ):
                valid = [
                    b for b in cal_bins.get(key, []) if b.get("count", 0) > 0
                ]
                if valid:
                    ax_rel.plot(
                        [b["mean_prob"] for b in valid],
                        [b["empirical_pos"] for b in valid],
                        "o-",
                        color=col,
                        label=lbl,
                    )
            ax_rel.set_title("Reliability Curve")
            ax_rel.set_xlabel("Mean Predicted P(TB)")
            ax_rel.set_ylabel("Empirical TB Fraction")
            ax_rel.legend(fontsize=8)
            ax_rel.grid(alpha=0.25)
            st.pyplot(fig_rel, use_container_width=True)
            plt.close(fig_rel)
        else:
            st.info("No binned calibration profile saved for this run.")

    err = det.get("errors") or {}
    if err:
        ec1, ec2 = st.columns(2)
        with ec1:
            n_fp = err.get("false_positives_count", fp)
            st.markdown(f"#### Top False Positives (Count: {n_fp})")
            st.table(pd.DataFrame(err.get("top_false_positives", [])[:10]))
        with ec2:
            n_fn = err.get("false_negatives_count", fn)
            st.markdown(f"#### Top False Negatives (Count: {n_fn})")
            st.table(pd.DataFrame(err.get("top_false_negatives", [])[:10]))


def render_methodology_and_docs_tab(bundle: dict[str, Any]) -> None:
    """Render research documentation, equations, splits, and CLI reference."""
    splits = bundle["index"].get("splits", [])
    st.subheader("Methodology, Data Hygiene & Reproducibility Standards")

    st.markdown(
        """
        <div class="workstation-card">
        <h4>1. Zero-Leakage Cohort Construction &amp; Confounder Audit</h4>
        <ul>
          <li><b>Canonical Dataset:</b> <code>data/v2/manifest.parquet</code>
          (7,800 lossless 518x518 PNGs across NIH/Belarus 7,000, Shenzhen 662,
          Montgomery 138).</li>
          <li><b>Patient &amp; Perceptual Clustering:</b> Uses Belarus regex
          <code>^(?P&lt;patient&gt;P\\d+)C\\d+X\\d+$</code>, Montgomery
          longitudinal links, and dual 64-bit pHash/dHash deduplication before
          splitting so zero patients or duplicates cross split boundaries.</li>
          <li><b>Confounder Disclosure:</b> <code>nih.zip</code> pairs NIH
          ChestX-ray14 Normal scans with Belarus NIAID TB scans (89.7% of
          pooled samples), explaining why pooled accuracy exceeds LOSO.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 2. Calibration, Thresholding & Bootstrap Equations")
        st.latex(
            r"p_{\text{cal}} = \sigma\!\left(\frac{z}{T^*}\right), "
            r"\quad T^* = \arg\min_{T > 0}\;\text{NLL}_{\text{val}}(z / T)"
        )
        st.latex(
            r"\tau_{\text{Youden}} = \arg\max_{\tau \in (0,1)} "
            r"\big(\text{Sens}_{\text{val}}(\tau) + "
            r"\text{Spec}_{\text{val}}(\tau) - 1\big)"
        )
        st.latex(
            r"\text{ECE} = \sum_{m=1}^{M}\frac{|B_m|}{n}"
            r"\big|\text{acc}(B_m) - \text{conf}(B_m)\big|"
        )
        st.caption(
            "Temperature Scaling and Youden/sens95 threshold locking are "
            "guarded by `assert_no_test_leakage()`. All 95% confidence "
            "intervals use 200-300 patient-cluster bootstrap replicates."
        )
    with c2:
        st.markdown("#### 3. Reproducible CLI Workflow")
        cmd_doc = "\n".join(
            [
                "# Build manifest and zero-leakage splits",
                ".venv/bin/tb data manifest --raw-dir data/raw "
                "--out-dir data/v2 --scheme pooled --seed 42",
                "",
                "# Train Approach 1 or Approach 2 experiment TOML",
                ".venv/bin/tb train --config "
                "configs/approach1_pooled/a1_convnext_tiny_best_s44.toml",
                "",
                "# Recompute metrics deterministically from predictions.csv",
                ".venv/bin/tb eval --run "
                "results/a1_pooled/a1_convnext_tiny_best_s44 --recompute",
                "",
                "# Build offline dashboard & auto-generate final report",
                ".venv/bin/tb dashboard build --results-dir results "
                "--dashboard-dir dashboard "
                "--export-html results/dashboard_export.html",
                ".venv/bin/tb report --results-dir results "
                "--out docs/final_report.md --readme README.md",
            ]
        )
        st.code(cmd_doc, language="bash")

    if splits:
        st.markdown("#### 4. Verified Split Partitions (`data/v2/splits/`)")
        srows = [
            {
                "Scheme": f"{s.get('scheme')} (s{s.get('seed')})",
                "Hash": f"{str(s.get('split_hash', ''))[:14]}...",
                "Train": s.get("counts", {}).get("train", {}).get("total", 0),
                "Val": s.get("counts", {}).get("val", {}).get("total", 0),
                "Test": s.get("counts", {}).get("test", {}).get("total", 0),
                "Leakage Audit": (
                    "PASS (0 overlap)"
                    if s.get("validator", {}).get("passed")
                    else "FAIL"
                ),
            }
            for s in splits
        ]
        st.table(pd.DataFrame(srows).set_index("Scheme"))

    st.warning(DISCLAIMER)


# ----------------------------------------------------------------------------
# Main Application Entry Point
# ----------------------------------------------------------------------------


def _acquire_radiograph_input(
    sample_path: str | None,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Acquire radiograph from sidebar benchmark selector or file uploader."""
    if sample_path and Path(sample_path).is_file():
        p_name = Path(sample_path).name
        gray_img = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
        st.image(
            gray_img,
            caption=f"Benchmark Cohort Sample: `{p_name}`",
            use_container_width=True,
        )
        return gray_img, None

    upload = st.file_uploader(
        "Upload Chest Radiograph (PNG, JPG, TIFF, or DICOM .dcm)",
        type=SUPPORTED_TYPES,
        help=f"Supported formats: {', '.join(SUPPORTED_TYPES)}",
    )
    if upload is None:
        return None, None
    try:
        gray_img, dicom_meta = _decode_uploaded_radiograph(
            upload.name, upload.getvalue()
        )
        st.image(
            gray_img,
            caption=f"Uploaded Radiograph: `{upload.name}`",
            use_container_width=True,
        )
        return gray_img, dicom_meta
    except Exception as exc:
        st.error(f"Invalid radiograph file: {exc}")
        return None, None


def _render_diagnosis_workspace(
    selected_model: str,
    threshold: float,
    skip_prep: bool,
    sample_path: str | None,
) -> None:
    col_img, col_pred = st.columns([1, 1.2], gap="large")

    with col_img:
        st.subheader("1. Radiograph Acquisition & IQA")
        gray_img, dicom_meta = _acquire_radiograph_input(sample_path)

        if gray_img is not None:
            _render_iqa_panel(_assess_radiograph_iqa(gray_img), dicom_meta)
        else:
            st.info(
                "Select a verified hospital sample in the sidebar or upload "
                "a chest X-ray (.png/.jpg/.dcm) to run IQA, 3-channel tensor "
                "decomposition, triage scoring, and Grad-CAM."
            )

        xai_cols = st.columns(2)
        cam_cmap_name = xai_cols[0].selectbox(
            "Grad-CAM Colormap", list(CAM_COLORMAPS.keys()), index=0
        )
        cam_alpha = xai_cols[1].slider(
            "Heatmap Blend Opacity", 0.15, 0.80, 0.45, 0.05
        )

    with col_pred:
        st.subheader("2. Inference Decision & Anatomical Explainability")
        if gray_img is None:
            st.markdown("Awaiting radiograph input for triage analysis.")
            return

        device = get_device()
        with st.spinner("Extracting radiomic channels & running model..."):
            proc_gray = gray_img
            is_sample = sample_path is not None and Path(sample_path).is_file()
            if not skip_prep and not is_sample:
                from tb_detection_model.data.make_dataset import (
                    preprocess_xray,
                )

                prep = preprocess_xray(
                    gray_img, target_size=(518, 518), normalize=False
                )
                if prep is not None:
                    proc_gray = prep

            tensor_3ch, channels = prepare_3channel_tensor(proc_gray)
            cam_result = None
            cam_label = selected_model

            if selected_model == ENSEMBLE_NAME:
                models = load_ensemble_models()
                pred = run_ensemble_inference(
                    tensor_3ch, models, device, threshold
                )
                cam_key = (
                    "convnext"
                    if "convnext" in models
                    else next(iter(models.keys()), None)
                )
                if cam_key is not None:
                    cam_label = ENSEMBLE_CANDIDATE_WEIGHTS[cam_key][2]
                    cam_result = _compute_saliency(
                        models[cam_key],
                        tensor_3ch,
                        cam_alpha,
                        CAM_COLORMAPS[cam_cmap_name],
                    )
            else:
                model = load_single_model(selected_model)
                pred = run_single_inference(
                    tensor_3ch, model, device, threshold
                )
                cam_result = _compute_saliency(
                    model,
                    tensor_3ch,
                    cam_alpha,
                    CAM_COLORMAPS[cam_cmap_name],
                )

        render_prediction_card(pred)
        _render_xai_panel(cam_result, cam_label, channels[0])
        render_radiomic_channels(channels)


def main() -> None:
    """Dashboard entry point."""
    st.set_page_config(
        page_title="TB-Bench Clinical Research Workstation",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STYLE, unsafe_allow_html=True)

    st.markdown(
        '<div class="clinical-masthead">'
        '<div class="kicker">'
        "MULTI-CENTER THORACIC RADIOGRAPHY RESEARCH PLATFORM"
        "</div>"
        f"<h1>{TITLE}</h1>"
        '<p class="sub">'
        "Real-Time Radiograph Triage, Grad-CAM Quadrant Explainability, "
        "Radiomic IQA, and Live 173-Run Evaluation Registry"
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="alert-strip">'
        f"<strong>Research Use Governance:</strong> {DISCLAIMER}"
        "</div>",
        unsafe_allow_html=True,
    )

    selected_model, threshold, skip_prep, sample_path = render_sidebar()
    bundle = load_results_bundle(str(results_root()))

    tab_diag, tab_bench, tab_domain, tab_cal, tab_docs = st.tabs(
        [
            "Radiograph Analysis & XAI",
            "5-Approach Benchmark (173 Runs)",
            "Domain Shift, UMAP & Ensembles",
            "Calibration, Drift & Errors",
            "Methodology & Reproducibility",
        ]
    )

    with tab_diag:
        _render_diagnosis_workspace(
            selected_model, threshold, skip_prep, sample_path
        )
    with tab_bench:
        render_benchmark_workspace(bundle)
    with tab_domain:
        render_domain_and_foundation_workspace(bundle)
    with tab_cal:
        render_calibration_and_error_workspace(bundle)
    with tab_docs:
        render_methodology_and_docs_tab(bundle)


if __name__ == "__main__":
    main()
