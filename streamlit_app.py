"""Clinical Thoracic Radiograph Evaluation & Explainable AI Platform.

Single-CaseResult clinical research interface with verified inference parity,
anatomical 6-zone lung-mask Grad-CAM, all-model neutral occlusion, non-PII
provenance lookup, validation-vs-test calibration & confounding transparency,
and synchronized ReportLab PDF reporting.
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import pypdfium2 as pdfium
import streamlit as st
import torch

APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tb_detection.core.data.dicom_handler import (  # noqa: E402
    read_dicom_file,
    strip_dicom_phi_metadata,
)
from tb_detection.core.data.quality_check import (  # noqa: E402
    check_image_quality,
)
from tb_detection.core.eval.benchmark_artifacts import (  # noqa: E402
    BENCHMARK_METADATA_PATH,
    load_benchmark_metadata,
)
from tb_detection.core.eval.case_result import (  # noqa: E402
    ALL_ATTRIBUTION_REGIONS,
    LUNG_ZONE_CODES,
    CaseResult,
)
from tb_detection.core.eval.charts import (  # noqa: E402
    build_model_cutoff_chart,
    build_occlusion_chart,
    build_reliability_chart,
    build_xai_viewer_figure,
)
from tb_detection.core.eval.multi_approach_inference import (  # noqa: E402
    ApproachModelSpec,
    assemble_case_result,
    build_provenance_info,
    compute_lung_zone_occlusion,
    default_approach_specs,
    evaluate_single_model_case,
    load_approach_model,
    resolve_eval_transform_config,
)
from tb_detection.core.eval.pdf_report import (  # noqa: E402
    generate_patient_pdf_report,
)
from tb_detection.core.eval.sentences import (  # noqa: E402
    fmt_auc,
    fmt_pct,
    fmt_pp,
)
from tb_detection.core.transforms.pipeline import (  # noqa: E402
    apply_transform_mode,
    resize_with_padding,
)

SUPPORTED_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "dcm"]
MAX_UPLOAD_MB = 25
MAX_PIXELS = 100_000_000
FOOTER_TEXT = (
    "Research prototype. Not reviewed by a radiologist. Not for diagnosis or "
    "treatment decisions."
)

SAMPLE_CASES: dict[str, str | None] = {
    "None (Use file upload)": None,
    "Shenzhen Normal Case (CHNCXR_0005_0, v2 clean)": (
        "data/v2/images/shenzhen/Normal/shenzhen__CHNCXR_0005_0.png"
    ),
    "Shenzhen Normal Legacy CLAHE (CHNCXR_0005_0)": (
        "data/processed/test/Normal/CHNCXR_0005_0.png"
    ),
    "Shenzhen TB Case (CHNCXR_0340_1, v2 clean)": (
        "data/v2/images/shenzhen/TB/shenzhen__CHNCXR_0340_1.png"
    ),
    "Montgomery TB Case (MCUCXR_0104_1, v2 clean)": (
        "data/v2/images/montgomery/TB/montgomery__MCUCXR_0104_1.png"
    ),
    "Montgomery Normal Case (MCUCXR_0001_0, v2 clean)": (
        "data/v2/images/montgomery/Normal/montgomery__MCUCXR_0001_0.png"
    ),
}

COLORMAP_OPTIONS = ["viridis", "cividis", "magma"]


def results_root() -> Path:
    """Resolve representative checkpoint directory."""
    return APP_DIR / "results"


@st.cache_resource(show_spinner=False)
def load_all_approach_models() -> (
    list[tuple[ApproachModelSpec, Any, dict[str, Any], dict[str, Any]]]
):
    """Load and cache all 5 representative PyTorch models."""
    device = torch.device("cpu")
    root = results_root()
    if not root.is_dir():
        return []
    loaded: list[
        tuple[ApproachModelSpec, Any, dict[str, Any], dict[str, Any]]
    ] = []
    for spec in default_approach_specs(root):
        try:
            model, metrics, cfg = load_approach_model(spec, device=device)
            loaded.append((spec, model, metrics, cfg))
        except Exception:
            continue
    return loaded


def decode_uploaded_radiograph(
    raw_bytes: bytes, filename: str
) -> tuple[
    np.ndarray | None, dict[str, Any], dict[str, Any] | None, str | None
]:
    """Decode PNG/JPG/BMP/TIFF/DICOM in memory and strip DICOM PHI."""
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        return None, {}, None, f"File exceeds {MAX_UPLOAD_MB} MB limit."

    sha_full = hashlib.sha256(raw_bytes).hexdigest()
    sha_short = sha_full[:12]
    ext = Path(filename).suffix.lower()

    if ext == ".dcm":
        try:
            gray, meta = read_dicom_file(BytesIO(raw_bytes))
            clean_meta = strip_dicom_phi_metadata(meta)
            props = {
                "filename": Path(filename).name,
                "format": "DICOM",
                "width": int(gray.shape[1]),
                "height": int(gray.shape[0]),
                "size_kb": round(len(raw_bytes) / 1024.0, 1),
                "sha256": sha_short,
                "sha256_full": sha_full,
                "mean_intensity": round(float(gray.mean()), 2),
                "std_intensity": round(float(gray.std()), 2),
            }
            return gray, props, clean_meta, None
        except Exception as exc:
            return None, {}, None, f"Could not decode DICOM file: {exc}"

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            if img.width * img.height > MAX_PIXELS:
                return None, {}, None, "Image pixel dimensions exceed limit."
            fmt = img.format or "IMG"
            mode = img.mode
            gray = np.array(img.convert("L"), dtype=np.uint8)
    except Exception as exc:
        return None, {}, None, f"Could not decode image: {exc}"

    props = {
        "filename": Path(filename).name,
        "format": f"{fmt} ({mode})",
        "width": int(gray.shape[1]),
        "height": int(gray.shape[0]),
        "size_kb": round(len(raw_bytes) / 1024.0, 1),
        "sha256": sha_short,
        "sha256_full": sha_full,
        "mean_intensity": round(float(gray.mean()), 2),
        "std_intensity": round(float(gray.std()), 2),
    }
    return gray, props, None, None


@st.cache_data(show_spinner=False, max_entries=16)
def _run_cached_case_pipeline(
    sha256_full: str,
    raw_gray_bytes: bytes,
    shape_hw: tuple[int, int],
    props: dict[str, Any],
    dicom_meta: dict[str, Any] | None,
    user_known_label: str,
    ensemble_cutoff: float,
    pa_orientation: bool,
    run_occlusion: bool,
    use_validation_cutoffs: bool,
) -> tuple[CaseResult, bytes]:
    """Compute and cache deterministic CaseResult + synchronized PDF."""
    raw_gray = np.frombuffer(raw_gray_bytes, dtype=np.uint8).reshape(shape_hw)
    return _evaluate_uncached_pipeline(
        raw_gray,
        props,
        dicom_meta,
        user_known_label,
        ensemble_cutoff,
        pa_orientation,
        run_occlusion,
        use_validation_cutoffs,
    )


def _evaluate_uncached_pipeline(
    raw_gray: np.ndarray,
    props: dict[str, Any],
    dicom_meta: dict[str, Any] | None,
    user_known_label: str,
    ensemble_cutoff: float,
    pa_orientation: bool,
    run_occlusion: bool,
    use_validation_cutoffs: bool,
    status_cb: Any = None,
) -> tuple[CaseResult, bytes]:
    if status_cb:
        status_cb("Loading model checkpoints...", 0.05)
    loaded = load_all_approach_models()
    if not loaded:
        raise RuntimeError("No representative checkpoints found in results/.")

    device = torch.device("cpu")
    iqa = check_image_quality(raw_gray)
    disp518 = resize_with_padding(raw_gray, (518, 518))
    arr3 = apply_transform_mode(
        disp518, transform_mode="otsu_nov21", normalize=False
    )
    rads = tuple(
        (np.clip(arr3[k], 0.0, 1.0) * 255.0).astype(np.uint8) for k in range(3)
    )
    if status_cb:
        status_cb("Matching non-PII manifest hashes & provenance...", 0.15)
    prov, split_map = build_provenance_info(
        raw_gray,
        props,
        dicom_meta,
        user_known_label=user_known_label,
        pa_orientation=pa_orientation,
    )
    bmeta = load_benchmark_metadata(BENCHMARK_METADATA_PATH)

    model_results = []
    n_tot = max(1, len(loaded))
    for i, (spec, model, metrics, cfg_json) in enumerate(loaded):
        if status_cb:
            frac = 0.20 + 0.65 * (i / n_tot)
            msg = f"Evaluating {spec.short_title} (inference, Grad-CAM"
            msg += ", occlusion)..." if run_occlusion else ")..."
            status_cb(msg, frac)
        thr_ov = None if use_validation_cutoffs else ensemble_cutoff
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

    if status_cb:
        status_cb("Building verified verdict & PDF report...", 0.90)
    case = assemble_case_result(
        provenance=prov,
        iqa_result=iqa,
        original_gray=raw_gray,
        radiomic_channels=(rads[0], rads[1], rads[2]),
        models=model_results,
        ensemble_cutoff=ensemble_cutoff,
        benchmark_meta=bmeta,
    )
    pdf_bytes = generate_patient_pdf_report(case, case_label=props["filename"])
    if status_cb:
        status_cb("Analysis complete.", 1.0)
    return case, pdf_bytes


@st.cache_data(show_spinner=False, max_entries=16)
def run_lazy_occlusion_for_case(
    sha256_full: str,
    raw_gray_bytes: bytes,
    shape_hw: tuple[int, int],
    pa_orientation: bool,
    ensemble_cutoff: float,
    use_validation_cutoffs: bool,
    model_key: str,
    baseline_cal_prob: float,
    active_cutoff: float,
    zones: Any,
    lung_mask_bytes: bytes | None,
    lung_shape: tuple[int, int] | None,
) -> Any:
    """Compute cached 6-zone neutral occlusion lazily if deferred."""
    raw_gray = np.frombuffer(raw_gray_bytes, dtype=np.uint8).reshape(shape_hw)
    loaded = load_all_approach_models()
    match = next((x for x in loaded if x[0].key == model_key), None)
    if match is None:
        return None
    spec, model, metrics, cfg_json = match
    eval_cfg = resolve_eval_transform_config(spec, metrics, cfg_json)
    lm = (
        np.frombuffer(lung_mask_bytes, dtype=np.uint8).reshape(lung_shape)
        if lung_mask_bytes and lung_shape
        else None
    )
    return compute_lung_zone_occlusion(
        model=model,
        raw_gray=raw_gray,
        eval_cfg=eval_cfg,
        temperature=float(metrics["calibration"]["temperature"]),
        baseline_cal_prob=baseline_cal_prob,
        active_cutoff=active_cutoff,
        zones=zones,
        pa_orientation=pa_orientation,
        device=torch.device("cpu"),
        precomputed_lung_mask=lm,
    )


def _inject_clinical_styles() -> None:
    """Apply restrained clinical palette and bundled local SIL OFL fonts."""
    css = """
    <style>
    @font-face {
      font-family: 'Source Sans 3';
      font-style: normal;
      font-weight: 400;
      src: url('./app/static/fonts/SourceSans3-Regular.ttf')
           format('truetype');
    }
    @font-face {
      font-family: 'Source Sans 3';
      font-style: normal;
      font-weight: 600;
      src: url('./app/static/fonts/SourceSans3-SemiBold.ttf')
           format('truetype');
    }
    @font-face {
      font-family: 'Source Sans 3';
      font-style: normal;
      font-weight: 700;
      src: url('./app/static/fonts/SourceSans3-Bold.ttf')
           format('truetype');
    }
    @font-face {
      font-family: 'Source Serif 4';
      font-style: normal;
      font-weight: 400;
      src: url('./app/static/fonts/SourceSerif4-Regular.ttf')
           format('truetype');
    }
    @font-face {
      font-family: 'Source Serif 4';
      font-style: normal;
      font-weight: 700;
      src: url('./app/static/fonts/SourceSerif4-Bold.ttf')
           format('truetype');
    }
    @font-face {
      font-family: 'IBM Plex Mono';
      font-style: normal;
      font-weight: 400;
      src: url('./app/static/fonts/IBMPlexMono-Regular.ttf')
           format('truetype');
    }
    html, body, [class*="css"] {
      font-family: 'Source Sans 3', sans-serif;
      color: #1F2933;
      background-color: #FFFFFF;
    }
    .block-container {
      padding-top: 2.2rem;
      padding-bottom: 2.2rem;
      max-width: 1260px;
    }
    [data-testid="stSidebar"] {
      background-color: #F8FAFC;
      border-right: 1px solid #CBD2D9;
    }
    p.prose-serif {
      font-family: 'Source Serif 4', serif;
      color: #1F2933;
      line-height: 1.55;
      margin-bottom: 0.55rem;
    }
    .mono-code {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.85em;
      color: #1F2933;
    }
    table, [data-testid="stDataFrame"] {
      font-variant-numeric: tabular-nums;
    }
    .case-header {
      border-bottom: 1px solid #CBD2D9;
      padding-bottom: 0.6rem;
      margin-bottom: 0.9rem;
      font-size: 0.88rem;
      color: #52606D;
    }
    .verdict-strip {
      border: 1px solid #CBD2D9;
      background-color: #FFFFFF;
      padding: 0.85rem 1.05rem;
      margin-bottom: 0.8rem;
    }
    .verdict-above { border-left: 4px solid #B42318; }
    .verdict-below { border-left: 4px solid #0F766E; }
    .verdict-indet { border-left: 4px solid #B7791F; }
    .verdict-title {
      font-size: 1.35rem;
      font-weight: 700;
      margin-bottom: 0.15rem;
    }
    .verdict-above .verdict-title { color: #B42318; }
    .verdict-below .verdict-title { color: #0F766E; }
    .verdict-indet .verdict-title { color: #B7791F; }
    .clinical-foot {
      margin-top: 1.5rem;
      padding-top: 0.6rem;
      border-top: 1px solid #CBD2D9;
      font-size: 0.80rem;
      color: #52606D;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def _render_sidebar() -> dict[str, Any]:
    st.sidebar.header("Case Acquisition")
    upload = st.sidebar.file_uploader(
        "Upload Chest X-Ray (PNG, JPG, BMP, TIFF, DICOM)",
        type=SUPPORTED_TYPES,
        key="cxr_uploader",
    )
    sample_key = st.sidebar.selectbox(
        "Reference Radiograph Sample",
        list(SAMPLE_CASES.keys()),
        index=1,
    )

    known_label_choice = st.sidebar.selectbox(
        "Known Ground-Truth Label",
        ["Auto (manifest / filename hint)", "Unknown", "Normal", "TB"],
        index=0,
        help="Override any manifest or filename-inferred ground-truth label.",
    )
    if known_label_choice.startswith("Auto"):
        known_override = "Auto"
    else:
        known_override = known_label_choice

    st.sidebar.markdown("---")
    st.sidebar.header("Orientation & Threshold")
    orient = st.sidebar.radio(
        "Radiograph Orientation",
        ["PA standard (image-left = patient right)", "Reversed / AP"],
        index=0,
    )
    pa_orient = orient.startswith("PA standard")
    ens_cutoff = (
        st.sidebar.slider(
            "Ensemble Cutoff (%)",
            min_value=30.0,
            max_value=70.0,
            value=45.0,
            step=1.0,
            help="UI prototype heuristic cutoff (default 45.0%).",
        )
        / 100.0
    )
    use_val_cutoffs = st.sidebar.checkbox(
        "Use validation Youden cutoff per model",
        value=True,
    )

    st.sidebar.markdown("---")
    st.sidebar.header("Display & Diagnostics")
    run_occ = st.sidebar.checkbox(
        "Run neutral occlusion across all 5 models", value=True
    )
    show_tech = st.sidebar.checkbox("Show technical codes & IDs", value=False)
    st.sidebar.caption("Images are processed in memory and not saved.")

    return {
        "upload": upload,
        "sample_path": SAMPLE_CASES[sample_key],
        "known_override": known_override,
        "pa_orientation": pa_orient,
        "ensemble_cutoff": ens_cutoff,
        "use_val_cutoffs": use_val_cutoffs,
        "run_occlusion": run_occ,
        "show_tech": show_tech,
    }


def _render_case_header(case: CaseResult, show_tech: bool) -> None:
    p = case.provenance
    src_txt = (
        f"{p.matched_source} / {p.matched_hospital} ({p.match_type})"
        if p.matched_manifest
        else "Unmatched external upload"
    )
    lbl_txt = (
        f"{p.effective_known_label} ({p.known_label_source})"
        if p.effective_known_label
        else "Unknown"
    )
    iqa_txt = f"{'PASS' if case.iqa_passed else 'FAIL'} ({case.iqa_code})"
    st.markdown(
        '<div class="case-header">'
        f"<b>File:</b> {p.filename} &nbsp;|&nbsp; "
        f'<b>SHA-256:</b> <span class="mono-code">{p.sha256}</span> '
        "&nbsp;|&nbsp; "
        f"<b>Size:</b> {p.size_kb:.1f} KB ({p.width}x{p.height} px, "
        f"{p.file_format}) &nbsp;|&nbsp; "
        f"<b>Source:</b> {src_txt} &nbsp;|&nbsp; "
        f"<b>Known label:</b> {lbl_txt} &nbsp;|&nbsp; "
        f"<b>Quality check:</b> {iqa_txt}"
        "</div>",
        unsafe_allow_html=True,
    )
    if (
        p.filename_inferred_label
        and p.known_label_source == "filename_pattern"
    ):
        st.caption(p.filename_inference_note)
    if p.legacy_clahe_warning:
        st.warning(p.legacy_clahe_warning)
    if show_tech and p.dicom_technical_metadata:
        with st.expander(
            "DICOM Technical Metadata (PHI Stripped)", expanded=False
        ):
            st.json(p.dicom_technical_metadata)


def _render_result_panel(case: CaseResult, show_tech: bool) -> None:
    v = case.verdict
    cls_map = {
        "Above threshold": "verdict-above",
        "Below threshold": "verdict-below",
        "Indeterminate": "verdict-indet",
    }
    css_cls = cls_map.get(v.state, "verdict-indet")
    st.markdown(
        f'<div class="verdict-strip {css_cls}">'
        f'<div class="verdict-title">{v.state}</div>'
        f'<div><b>Ensemble TB score:</b> <span class="mono-code">'
        f"{fmt_pct(v.ensemble_tb_prob)}</span> vs. cutoff "
        f'<span class="mono-code">{fmt_pct(v.ensemble_cutoff)}</span> '
        f"({fmt_pp(v.margin_pp)}) &nbsp;|&nbsp; "
        f"<b>Votes above own cutoff:</b> {v.models_above_cutoff} of "
        f"{v.total_models} &nbsp;|&nbsp; "
        f"<b>Above 50.0%:</b> {v.models_above_50pct} of {v.total_models} "
        "&nbsp;|&nbsp; "
        f"<b>Range:</b> {fmt_pct(v.min_prob)} to {fmt_pct(v.max_prob)} "
        f"({fmt_pp(v.spread_range_pp, signed=False)}, std "
        f"{fmt_pp(v.prob_std_pp, signed=False)})</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p class="prose-serif">{case.summary_sentences["headline"]}</p>',
        unsafe_allow_html=True,
    )
    if case.provenance.effective_known_label:
        st.markdown(
            f'<p class="prose-serif"><b>Outcome check:</b> '
            f'{case.summary_sentences["outcome"]}</p>',
            unsafe_allow_html=True,
        )
    if show_tech:
        st.caption(v.indeterminate_rule_description)


def _render_models_glance(case: CaseResult, show_tech: bool) -> None:
    st.subheader("Models at a glance")
    rows: list[dict[str, Any]] = []
    for m in case.models:
        warn_short = "; ".join(m.warning_badges) if m.warning_badges else "-"
        if len(warn_short) > 22:
            warn_short = warn_short[:19] + "..."
        row: dict[str, Any] = {
            "Model": m.short_title,
            "Grp": m.approach_code.split("_")[0].upper(),
            "TB score": fmt_pct(m.calibrated_tb_prob),
            "Raw / T*": (
                f"{fmt_pct(m.raw_tb_prob)} / {m.temperature:.2f}"
            ),
            "Cutoff": fmt_pct(m.active_cutoff),
            "Val spec": (
                fmt_pct(m.val_specificity_at_cutoff)
                if m.val_specificity_at_cutoff is not None
                else "n/a"
            ),
            "Output vs known label": (
                f"{'Above' if m.above_cutoff else 'Below'} "
                f"({m.outcome_vs_known_label})"
            ),
            "Unseen acc": m.unseen_accuracy_str,
            "Flags": warn_short,
        }
        if show_tech:
            row["Transform & run"] = (
                f"{m.input_size[0]}x{m.input_size[1]} {m.transform_mode} "
                f"({m.eval_augmentation_mode}) | {m.split_in_model}"
            )
        rows.append(row)

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    fig = build_model_cutoff_chart(case)
    st.pyplot(fig, clear_figure=True)

    with st.expander(
        "What if the ensemble were different? (Sensitivity check)",
        expanded=False,
    ):
        st.caption(
            "Heuristic UI weights (25/22/18/20/15%) and 45.0% cutoff were not "
            "jointly validated as an A5 run. Lower-generalization A2 (72.7% "
            "unseen acc) and A4 (78.3% acc) hold 33.0% of weight. Alternative "
            "aggregations for this image are shown for transparency only:"
        )
        wi_df = pd.DataFrame(
            [
                {
                    "Formulation": r["Scheme"],
                    "TB score": r["TB Score"],
                    "Cutoff": r["Cutoff"],
                    "Call": r["Raw Call"],
                }
                for r in case.verdict.what_if_ensembles
            ]
        )
        st.dataframe(wi_df, hide_index=True, width="stretch")


def _render_unified_xai_viewer(case: CaseResult) -> None:
    st.subheader("Interactive radiograph & attribution viewer")
    titles = [m.short_title for m in case.models]
    selected_title = st.segmented_control(
        "Select model",
        titles,
        default=titles[0],
        key="xai_viewer_model",
    )
    if selected_title is None:
        selected_title = titles[0]
    m = next(x for x in case.models if x.short_title == selected_title)

    c1, c2, c3, c4, c5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.1])
    show_lung = c1.checkbox("Lung mask", value=True, key="v_lung")
    show_cam = c2.checkbox("Grad-CAM", value=True, key="v_cam")
    show_cnt = c3.checkbox("Contours", value=True, key="v_cnt")
    side_by_side = c4.checkbox(
        "Side-by-side unmodified", value=True, key="v_sbs"
    )
    cmap = c5.selectbox("Colormap", COLORMAP_OPTIONS, index=0, key="v_cmap")
    opacity = st.slider(
        "Grad-CAM opacity", 0.15, 0.85, 0.45, 0.05, key="v_alpha"
    )

    fig = build_xai_viewer_figure(
        m,
        show_lung_mask=show_lung,
        show_gradcam=show_cam,
        show_contours=show_cnt,
        side_by_side=side_by_side,
        opacity=opacity,
        cmap_name=cmap,
    )
    st.pyplot(fig, clear_figure=True)

    occ = m.occlusion
    facts = [
        {
            "Peak location": f"{m.zones.peak_region_name} at "
            f"{m.zones.peak_coords} on {m.zones.peak_grid_size[0]}x"
            f"{m.zones.peak_grid_size[1]} grid",
            "Highest-mean lung zone": m.zones.highest_mean_lung_zone_name,
            "Inside lung": f"{m.zones.inside_lung_fraction * 100:.1f}%",
            "Outside / Border": (
                f"{m.zones.outside_lung_fraction * 100:.1f}% / "
                f"{m.zones.border_marker_fraction * 100:.1f}%"
            ),
            "Occlusion strongest": (
                f"{occ.strongest_support_zone} "
                f"({fmt_pp(occ.strongest_delta_pp)})"
                if occ
                else "not computed"
            ),
            "Attention vs occlusion": occ.agreement_status if occ else "n/a",
        }
    ]
    st.dataframe(pd.DataFrame(facts), hide_index=True, width="stretch")
    if m.training_overlap_warning:
        st.warning(m.training_overlap_warning)
    st.markdown(
        f'<p class="prose-serif">{m.reasoning_sentence}</p>',
        unsafe_allow_html=True,
    )


def render_tab_analysis(case: CaseResult, show_tech: bool) -> None:
    """Tab 1: Header, three-state verdict, model table + dot chart, viewer."""
    _render_case_header(case, show_tech)
    _render_result_panel(case, show_tech)
    st.divider()
    _render_models_glance(case, show_tech)
    st.divider()
    _render_unified_xai_viewer(case)


def render_tab_explainability(case: CaseResult) -> None:
    """Tab 2: Lung-zone attribution matrix, occlusion charts, agreement."""
    st.subheader("Lung-zone mean attribution across models")
    st.caption(
        f"{case.provenance.lr_orientation}. Regions split each segmented "
        "lung vertically into upper (U), middle (M), and lower (L) thirds; "
        "non-lung neck, diaphragm, borders, and L/R markers form Outside."
    )
    z_rows = []
    for m in case.models:
        row: dict[str, Any] = {"Model": m.short_title}
        for z in ALL_ATTRIBUTION_REGIONS:
            row[z] = f"{m.zones.mean_region_energies.get(z, 0.0):.3f}"
        row["Inside lung"] = f"{m.zones.inside_lung_fraction * 100:.1f}%"
        row["Border/marker"] = f"{m.zones.border_marker_fraction * 100:.1f}%"
        row["Peak zone"] = m.zones.peak_region
        row["Peak=Mean"] = "Yes" if m.zones.peak_vs_mean_agree else "No"
        z_rows.append(row)
    st.dataframe(pd.DataFrame(z_rows), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Neutral-fill lung-zone occlusion perturbation (all models)")
    st.caption(case.summary_sentences["occlusion_note"])

    occ_rows = []
    for m in case.models:
        occ = m.occlusion
        if occ is None:
            occ_rows.append({"Model": m.short_title, "Status": "Disabled"})
            continue
        row = {"Model": m.short_title}
        for z in LUNG_ZONE_CODES:
            row[z] = fmt_pp(occ.deltas_pp.get(z, 0.0))
        row["Flip"] = (
            f"Yes ({', '.join(occ.flipped_zones)})"
            if occ.decision_flipped
            else "No"
        )
        row["Agreement"] = occ.agreement_status
        row["Black-patch delta"] = f"Max {occ.max_black_diff_pp:.1f} pp"
        occ_rows.append(row)
    st.dataframe(pd.DataFrame(occ_rows), hide_index=True, width="stretch")

    cols = st.columns(2)
    for idx, m in enumerate(case.models):
        with cols[idx % 2]:
            fig = build_occlusion_chart(m)
            st.pyplot(fig, clear_figure=True)
            if m.occlusion and m.occlusion.max_black_diff_pp > 2.0:
                st.caption(m.occlusion.sensitivity_note)

    st.divider()
    st.markdown(
        f'<p class="prose-serif"><b>Explainability scope:</b> '
        f'{case.summary_sentences["xai_limitation"]}</p>',
        unsafe_allow_html=True,
    )


def _format_ci_metric(m_dict: dict[str, Any], *, is_auc: bool = False) -> str:
    val = float(m_dict["value"])
    lo, hi = m_dict["ci95"]
    if is_auc:
        return f"{fmt_auc(val)} ({fmt_auc(lo)}-{fmt_auc(hi)})"
    return f"{fmt_pct(val)} ({fmt_pct(lo)}-{fmt_pct(hi)})"


def _build_pooled_benchmark_rows(
    bmeta: dict[str, Any],
) -> list[dict[str, Any]]:
    pooled_rows: list[dict[str, Any]] = []
    reps = bmeta.get("representative_models", {})
    short_sel = {
        "a1_convnext": "Best test seed (opt.)",
        "a1_dinov2": "Val AUC selected",
        "a3_biomedclip": "Clean pooled s42",
        "a4_privileged": "Clean N=800 subset",
    }
    for key in ("a1_convnext", "a1_dinov2", "a3_biomedclip", "a4_privileged"):
        e = reps.get(key)
        if not e:
            continue
        ov = e["overall"]
        pooled_rows.append(
            {
                "Run": e["run_id"],
                "Selection": short_sel.get(key, "Representative"),
                "Scans (Pts)": f"{ov['n']} ({ov['n_patients']})",
                "Acc (95% CI)": _format_ci_metric(ov["accuracy"]),
                "Sens (95% CI)": _format_ci_metric(ov["sensitivity"]),
                "Spec (95% CI)": _format_ci_metric(ov["specificity"]),
                "ROC-AUC (95% CI)": _format_ci_metric(
                    ov["roc_auc"], is_auc=True
                ),
            }
        )
    comp = bmeta.get("convnext_val_selected_comparator")
    if comp:
        ov = comp["overall"]
        pooled_rows.append(
            {
                "Run": f"{comp['run_id']} (val)",
                "Selection": "Highest val AUC",
                "Scans (Pts)": f"{ov['n']} ({ov['n_patients']})",
                "Acc (95% CI)": _format_ci_metric(ov["accuracy"]),
                "Sens (95% CI)": _format_ci_metric(ov["sensitivity"]),
                "Spec (95% CI)": _format_ci_metric(ov["specificity"]),
                "ROC-AUC (95% CI)": _format_ci_metric(
                    ov["roc_auc"], is_auc=True
                ),
            }
        )
    for ens in bmeta.get("ensemble_runs", []):
        if ens["scheme"] == "pooled" and "E4" not in ens["run_id"]:
            ov = ens["overall"]
            pooled_rows.append(
                {
                    "Run": ens["run_id"],
                    "Selection": "A5 ensemble",
                    "Scans (Pts)": f"{ov['n']} ({ov['n_patients']})",
                    "Acc (95% CI)": _format_ci_metric(ov["accuracy"]),
                    "Sens (95% CI)": _format_ci_metric(ov["sensitivity"]),
                    "Spec (95% CI)": _format_ci_metric(ov["specificity"]),
                    "ROC-AUC (95% CI)": _format_ci_metric(
                        ov["roc_auc"], is_auc=True
                    ),
                }
            )
    return pooled_rows


def render_tab_performance(bmeta: dict[str, Any]) -> None:
    """Tab 3: Pooled vs unseen-site benchmarks, per-source & confounding."""
    if not bmeta:
        st.info("Benchmark metadata not available.")
        return

    st.subheader(
        "1. Pooled-site test performance (NIH/Belarus + Shenzhen + Montgomery)"
    )
    st.caption(
        "These numbers measure classification on pooled multi-site splits. "
        "Note: seed 44 ConvNeXt was selected as best across 5 test runs "
        "(optimistic vs. validation-selected seed 43 = 97.3% overall, "
        "82.1% Shenzhen)."
    )
    st.dataframe(
        pd.DataFrame(_build_pooled_benchmark_rows(bmeta)),
        hide_index=True,
        width="stretch",
    )

    st.markdown("**Per-source breakdown on pooled-site runs**")
    ps_rows = []
    reps = bmeta.get("representative_models", {})
    for key in ("a1_convnext", "a1_dinov2", "a3_biomedclip"):
        e = reps.get(key, {})
        for src, sdata in e.get("per_source", {}).items():
            np_cnt = sdata["n_patients"]
            ps_rows.append(
                {
                    "Run": e["run_id"],
                    "Source": src,
                    "Scans (Patients)": f"{sdata['n']} ({np_cnt})",
                    "Accuracy (95% CI)": _format_ci_metric(sdata["accuracy"]),
                    "Sensitivity": fmt_pct(sdata["sensitivity"]["value"]),
                    "Specificity": fmt_pct(sdata["specificity"]["value"]),
                    "ROC-AUC": fmt_auc(sdata["roc_auc"]["value"]),
                }
            )
    st.dataframe(pd.DataFrame(ps_rows), hide_index=True, width="stretch")

    st.divider()
    st.subheader("2. Unseen-site (Leave-One-Source-Out) generalization")
    st.caption(
        "Unseen-site evaluation removes hospital shortcuts by testing on a "
        "hospital strictly excluded from training."
    )
    loso_rows = []
    for e in bmeta.get("unseen_loso_runs", []) + [
        r
        for r in bmeta.get("ensemble_runs", [])
        if r["scheme"].startswith("loso_")
    ]:
        ov = e["overall"]
        loso_rows.append(
            {
                "Run": e["run_id"],
                "Held-out cohort": e["scheme"],
                "Scans (Patients)": f"{ov['n']} ({ov['n_patients']})",
                "Accuracy (95% CI)": _format_ci_metric(ov["accuracy"]),
                "Sensitivity": fmt_pct(ov["sensitivity"]["value"]),
                "Specificity": fmt_pct(ov["specificity"]["value"]),
                "ROC-AUC (95% CI)": _format_ci_metric(
                    ov["roc_auc"], is_auc=True
                ),
            }
        )
    st.dataframe(pd.DataFrame(loso_rows), hide_index=True, width="stretch")

    st.divider()
    st.subheader("3. Source confounding & shortcut check")
    conf = bmeta.get("confounding_analysis", {})
    if conf.get("available"):
        hb = conf["hospital_only_baseline"]
        sb = conf["source_only_baseline"]
        tot_s = conf["total_scans"]
        tot_p = conf["total_patients"]
        hb_acc = fmt_pct(hb["accuracy"])
        hb_auc = fmt_auc(hb["roc_auc"])
        sb_acc = fmt_pct(sb["accuracy"])
        st.markdown(
            '<p class="prose-serif">'
            f"Across N={tot_s} scans ({tot_p} patients), canonical group "
            '"nih" merges NIH Clinical Center (3,500 Normal, 0 TB) and '
            "Belarus (0 Normal, 3,500 TB). A hospital-identity predictor "
            f"without image pixels scores <b>{hb_acc} accuracy (AUC "
            f"{hb_auc})</b> on pooled_s44 test data, vs {sb_acc} using only "
            "the grouped source column. High pooled metrics (up to 98.3%) "
            "are therefore inflated by hospital-origin confounding, whereas "
            "within-source unconfounded accuracy is lower (Shenzhen 88.3% for "
            "ConvNeXt, LOSO unseen Shenzhen 72.7%).</p>",
            unsafe_allow_html=True,
        )
        hosp_df = pd.DataFrame(
            [
                {
                    "Source Group": r["source"],
                    "Hospital": r["hospital"],
                    "Scans": r["n_scans"],
                    "Patients": r["n_patients"],
                    "Normal": r["normal_count"],
                    "TB": r["tb_count"],
                    "TB prevalence": fmt_pct(r["tb_rate"]),
                }
                for r in conf.get("by_hospital", [])
            ]
        )
        st.dataframe(hosp_df, hide_index=True, width="stretch")


def render_tab_calibration(case: CaseResult, bmeta: dict[str, Any]) -> None:
    """Tab 4: Reliability diagrams, T* audit, and cutoff sensitivity strip."""
    st.subheader("1. Borderline check across alternative ensemble thresholds")
    alt_df = pd.DataFrame(case.verdict.alternative_threshold_verdicts)
    st.dataframe(alt_df, hide_index=True, width="stretch")
    st.caption(case.verdict.indeterminate_rule_description)

    st.divider()
    st.subheader("2. Temperature calibration & validation cutoff audit")
    cal_rows = []
    reps = bmeta.get("representative_models", {})
    for m in case.models:
        rm = reps.get(m.key, {})
        cal = rm.get("calibration", {})
        ece_b = cal.get("ece_before")
        ece_a = cal.get("ece_after")
        note = (
            m.atypical_calibration_note
            or "Standard temperature softening (T* >= 1.0)"
        )
        cal_rows.append(
            {
                "Model": m.short_title,
                "T*": f"{m.temperature:.2f}",
                "Cutoff (val Youden)": fmt_pct(m.active_cutoff),
                "Val spec at cutoff": (
                    fmt_pct(m.val_specificity_at_cutoff)
                    if m.val_specificity_at_cutoff is not None
                    else "n/a"
                ),
                "ECE before -> after": (
                    f"{ece_b:.3f} -> {ece_a:.3f}"
                    if ece_b is not None and ece_a is not None
                    else "n/a"
                ),
                "Calibration note": note,
            }
        )
    st.dataframe(pd.DataFrame(cal_rows), hide_index=True, width="stretch")

    cols = st.columns(2)
    for idx, m in enumerate(case.models):
        rm = reps.get(m.key)
        if not rm:
            continue
        with cols[idx % 2]:
            fig = build_reliability_chart(rm, title=m.short_title)
            st.pyplot(fig, clear_figure=True)


def render_tab_methodology(
    case: CaseResult, bmeta: dict[str, Any], show_tech: bool
) -> None:
    """Tab 5: Structured non-truncated model cards and dataset summary."""
    st.subheader("1. Implemented models & cutoff provenance")
    specs = default_approach_specs(results_root())
    model_map = {m.key: m for m in case.models}
    for sp in specs:
        m = model_map.get(sp.key)
        with st.expander(
            f"{sp.short_title} - {sp.approach_label}", expanded=False
        ):
            st.markdown(f"**Backbone:** {sp.backbone}")
            st.markdown(f"**Pretraining data:** {sp.pretraining_data}")
            st.markdown(f"**Training data:** {sp.training_data}")
            if m:
                aug_v = m.eval_augmentation_mode
                tx_v = f" | transform={m.transform_mode}" if show_tech else ""
                st.markdown(
                    f"**Input & preprocessing:** {m.input_size[0]}x"
                    f"{m.input_size[1]} | augmentation={aug_v}{tx_v}"
                )
                st.markdown(
                    f"**Threshold & T* selection:** {m.cutoff_criterion} on "
                    f"{m.cutoff_val_split}; tau={fmt_pct(m.active_cutoff)}, "
                    f"T*={m.temperature:.3f}."
                )
            st.markdown(f"**Known limits:** {sp.known_limits}")

    st.divider()
    st.subheader("2. Data splits, leakage controls & version traceability")
    st.markdown(
        '<p class="prose-serif">'
        "Canonical dataset splits group all scans by patient identifier and "
        "remove near-duplicates using 64-bit pHash/dHash clustering before "
        "partitioning into train, validation, and test sets (zero patient or "
        "near-duplicate leakage across splits). Performance tables are loaded "
        f"from versioned metadata (git commit <span class='mono-code'>"
        f"{bmeta.get('git_commit', 'unknown')}</span>, "
        f"{bmeta.get('n_total_benchmark_runs', 0)} validated runs).</p>",
        unsafe_allow_html=True,
    )


def render_tab_pdf(pdf_bytes: bytes, filename: str) -> None:
    """Tab 6: Downloadable CaseResult-driven PDF report with preview."""
    st.subheader("Research PDF Report")
    st.caption(
        "Generated directly from the same CaseResult object rendered above."
    )
    st.download_button(
        label="Download PDF research report (.pdf)",
        data=pdf_bytes,
        file_name=f"TB_Research_Report_{Path(filename).stem}.pdf",
        mime="application/pdf",
        type="primary",
    )
    doc = pdfium.PdfDocument(pdf_bytes)
    st.caption(
        f"Rendered preview ({len(doc)} pages, {len(pdf_bytes) / 1024:.0f} KB)"
    )
    for idx in range(len(doc)):
        page_img = doc[idx].render(scale=1.5).to_pil()
        st.image(
            page_img,
            caption=f"Page {idx + 1} of {len(doc)}",
            width="stretch",
        )


def _load_active_bytes(
    controls: dict[str, Any],
) -> tuple[bytes | None, str]:
    if controls["upload"] is not None:
        return (
            controls["upload"].getvalue(),
            str(controls["upload"].name),
        )
    if controls["sample_path"]:
        sp = Path(str(controls["sample_path"]))
        if not sp.is_absolute():
            sp = APP_DIR / sp
        if sp.is_file():
            return sp.read_bytes(), sp.name
    return None, "radiograph.png"


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="Thoracic Radiograph Analysis",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_clinical_styles()
    controls = _render_sidebar()
    raw_bytes, filename = _load_active_bytes(controls)

    if raw_bytes is None:
        st.info(
            "Upload a frontal chest X-ray (PNG, JPG, BMP, TIFF, DICOM) or "
            "choose a sample scan in the sidebar."
        )
        return

    gray, props, dicom_meta, err = decode_uploaded_radiograph(
        raw_bytes, filename
    )
    if err or gray is None:
        st.error(err or "Failed to load radiograph.")
        return

    cache_key = (
        props["sha256_full"],
        controls["known_override"],
        round(float(controls["ensemble_cutoff"]), 3),
        bool(controls["pa_orientation"]),
        bool(controls["run_occlusion"]),
        bool(controls["use_val_cutoffs"]),
    )
    session_store: dict[Any, Any] = st.session_state.setdefault(
        "v2_case_cache", {}
    )
    if cache_key in session_store:
        case, pdf_bytes = session_store[cache_key]
    else:
        status_holder = st.status(
            "Evaluating radiograph across 5 models...", expanded=True
        )
        prog_bar = status_holder.progress(0.0, text="Initializing...")

        def _on_step(msg: str, frac: float) -> None:
            prog_bar.progress(min(max(frac, 0.0), 1.0), text=msg)

        try:
            _on_step("Running cached model inference & Grad-CAM...", 0.25)
            case, pdf_bytes = _run_cached_case_pipeline(
                props["sha256_full"],
                gray.tobytes(),
                gray.shape,
                props,
                dicom_meta,
                controls["known_override"],
                float(controls["ensemble_cutoff"]),
                bool(controls["pa_orientation"]),
                bool(controls["run_occlusion"]),
                bool(controls["use_val_cutoffs"]),
            )
            _on_step("Completed analysis and PDF report.", 1.0)
            status_holder.update(
                label="Radiograph analysis complete",
                state="complete",
                expanded=False,
            )
            session_store.clear()
            session_store[cache_key] = (case, pdf_bytes)
        except Exception as exc:
            status_holder.update(label="Analysis failed", state="error")
            st.error(f"Analysis failed: {exc}")
            return

    bmeta = load_benchmark_metadata(BENCHMARK_METADATA_PATH)
    tabs = st.tabs(
        [
            "Radiograph Analysis & Predictions",
            "Explainable AI",
            "Performance",
            "Calibration & Thresholds",
            "Methodology & Pipeline",
            "PDF Research Report",
        ]
    )
    with tabs[0]:
        render_tab_analysis(case, bool(controls["show_tech"]))
    with tabs[1]:
        render_tab_explainability(case)
    with tabs[2]:
        render_tab_performance(bmeta)
    with tabs[3]:
        render_tab_calibration(case, bmeta)
    with tabs[4]:
        render_tab_methodology(case, bmeta, bool(controls["show_tech"]))
    with tabs[5]:
        render_tab_pdf(pdf_bytes, props["filename"])

    st.markdown(
        f'<div class="clinical-foot">{FOOTER_TEXT}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
