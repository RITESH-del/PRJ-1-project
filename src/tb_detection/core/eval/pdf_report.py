"""Synchronized ReportLab PDF research report driven strictly by CaseResult.

Renders identically sized metrics, three-state verdicts, verified sentences,
bundled SIL OFL typography, and Matplotlib clinical charts from the single
CaseResult object without recomputing any prediction, zone, or occlusion value.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from tb_detection.core.eval.benchmark_artifacts import (
    BENCHMARK_METADATA_PATH,
    load_benchmark_metadata,
)
from tb_detection.core.eval.case_result import (
    ALL_ATTRIBUTION_REGIONS,
    CaseResult,
)
from tb_detection.core.eval.charts import (
    build_model_cutoff_chart,
    build_occlusion_chart,
    build_xai_viewer_figure,
    figure_to_png_bytes,
)
from tb_detection.core.eval.sentences import fmt_auc, fmt_pct, fmt_pp

INK = colors.HexColor("#1F2933")
SLATE = colors.HexColor("#52606D")
HAIRLINE = colors.HexColor("#CBD2D9")
NAVY = colors.HexColor("#1F3A5F")
RED = colors.HexColor("#B42318")
TEAL = colors.HexColor("#0F766E")
AMBER = colors.HexColor("#B7791F")
BG_LIGHT = colors.HexColor("#F8FAFC")

FONTS_DIR = Path(__file__).resolve().parents[4] / "static" / "fonts"
_PDF_FONTS_LOADED = False


def _register_pdf_fonts() -> tuple[str, str, str, str]:
    global _PDF_FONTS_LOADED
    pairs = (
        ("SourceSans3", "SourceSans3-Regular.ttf"),
        ("SourceSans3-Bold", "SourceSans3-Bold.ttf"),
        ("SourceSerif4", "SourceSerif4-Regular.ttf"),
        ("IBMPlexMono", "IBMPlexMono-Regular.ttf"),
    )
    if not _PDF_FONTS_LOADED and FONTS_DIR.is_dir():
        for name, fname in pairs:
            p = FONTS_DIR / fname
            if p.is_file() and name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(p)))
        _PDF_FONTS_LOADED = True

    reg = set(pdfmetrics.getRegisteredFontNames())
    sans = "SourceSans3" if "SourceSans3" in reg else "Helvetica"
    sans_b = (
        "SourceSans3-Bold" if "SourceSans3-Bold" in reg else "Helvetica-Bold"
    )
    serif = "SourceSerif4" if "SourceSerif4" in reg else "Times-Roman"
    mono = "IBMPlexMono" if "IBMPlexMono" in reg else "Courier"
    return sans, sans_b, serif, mono


def _safe_txt(text: Any) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _build_styles() -> dict[str, ParagraphStyle]:
    sans, sans_b, serif, mono = _register_pdf_fonts()
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Heading1"],
            fontName=sans_b,
            fontSize=16.0,
            leading=19.5,
            textColor=INK,
            spaceAfter=3,
        ),
        "subtitle": ParagraphStyle(
            "ReportSub",
            parent=base["Normal"],
            fontName=sans,
            fontSize=9.2,
            leading=12.5,
            textColor=SLATE,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "SecH2",
            parent=base["Heading2"],
            fontName=sans_b,
            fontSize=11.5,
            leading=14.5,
            textColor=NAVY,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodySerif",
            parent=base["Normal"],
            fontName=serif,
            fontSize=9.2,
            leading=13.0,
            textColor=INK,
            spaceAfter=4,
        ),
        "ui": ParagraphStyle(
            "BodyUI",
            parent=base["Normal"],
            fontName=sans,
            fontSize=8.5,
            leading=11.5,
            textColor=INK,
            spaceAfter=3,
        ),
        "small": ParagraphStyle(
            "SmallCell",
            parent=base["Normal"],
            fontName=sans,
            fontSize=7.8,
            leading=10.2,
            textColor=INK,
        ),
        "mono": ParagraphStyle(
            "MonoCell",
            parent=base["Normal"],
            fontName=mono,
            fontSize=7.8,
            leading=10.2,
            textColor=INK,
        ),
    }


def _styled_table(
    rows: list[list[Any]], col_widths: list[float], *, sans: str, sans_b: str
) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), sans_b),
                ("FONTSIZE", (0, 0), (-1, 0), 8.0),
                ("FONTNAME", (0, 1), (-1, -1), sans),
                ("FONTSIZE", (0, 1), (-1, -1), 7.8),
                ("TEXTCOLOR", (0, 1), (-1, -1), INK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.45, HAIRLINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _draw_chrome(
    canvas: Canvas, doc: SimpleDocTemplate, case: CaseResult
) -> None:
    sans, _, _, mono = _register_pdf_fonts()
    canvas.saveState()
    w, h = letter
    canvas.setFont(sans, 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        0.55 * inch,
        h - 0.36 * inch,
        f"TB Detection Research Prototype | Case: {case.provenance.filename}",
    )
    canvas.setFont(mono, 7.2)
    canvas.drawRightString(
        w - 0.55 * inch,
        h - 0.36 * inch,
        f"SHA-256: {case.provenance.sha256} | Page {doc.page}",
    )
    canvas.setStrokeColor(HAIRLINE)
    canvas.line(0.55 * inch, h - 0.43 * inch, w - 0.55 * inch, h - 0.43 * inch)

    canvas.line(0.55 * inch, 0.50 * inch, w - 0.55 * inch, 0.50 * inch)
    canvas.setFont(sans, 7.4)
    canvas.drawString(
        0.55 * inch,
        0.34 * inch,
        case.summary_sentences["footer"],
    )
    canvas.drawRightString(
        w - 0.55 * inch,
        0.34 * inch,
        f"git:{case.results_git_commit}",
    )
    canvas.restoreState()


def _append_pdf_benchmarks_section(
    story: list[Any],
    bmeta: dict[str, Any],
    styles: dict[str, ParagraphStyle],
    *,
    sans: str,
    sans_b: str,
) -> None:
    story.append(
        Paragraph(
            "4. Pooled vs. Unseen-Site Benchmarks & Confounding Disclosure",
            styles["h2"],
        )
    )
    reps = bmeta.get("representative_models", {})
    perf_rows: list[list[Any]] = [
        [
            "Model / Ensemble",
            "Setting",
            "n Scans (Patients)",
            "Acc",
            "Sens",
            "Spec",
            "ROC-AUC",
        ]
    ]
    for entry in reps.values():
        ov = entry["overall"]
        perf_rows.append(
            [
                Paragraph(_safe_txt(entry["run_id"]), styles["small"]),
                entry["scheme"],
                f"{ov['n']} ({ov['n_patients']})",
                fmt_pct(ov["accuracy"]["value"]),
                fmt_pct(ov["sensitivity"]["value"]),
                fmt_pct(ov["specificity"]["value"]),
                fmt_auc(ov["roc_auc"]["value"]),
            ]
        )
    ens_focus = {
        "a5_pooled_E2_weighted_avg_s42",
        "a5_loso_shenzhen_E2_weighted_avg_s42",
        "a5_loso_montgomery_E6_diverse_technique_s42",
        "a5_loso_nih_E2_weighted_avg_s42",
    }
    for ens in bmeta.get("ensemble_runs", []):
        if ens["run_id"] not in ens_focus:
            continue
        ov = ens["overall"]
        perf_rows.append(
            [
                Paragraph(_safe_txt(ens["run_id"]), styles["small"]),
                ens["scheme"],
                f"{ov['n']} ({ov['n_patients']})",
                fmt_pct(ov["accuracy"]["value"]),
                fmt_pct(ov["sensitivity"]["value"]),
                fmt_pct(ov["specificity"]["value"]),
                fmt_auc(ov["roc_auc"]["value"]),
            ]
        )
    story.append(
        _styled_table(
            perf_rows,
            [
                2.05 * inch,
                1.05 * inch,
                1.05 * inch,
                0.70 * inch,
                0.70 * inch,
                0.70 * inch,
                0.85 * inch,
            ],
            sans=sans,
            sans_b=sans_b,
        )
    )

    conf = bmeta.get("confounding_analysis", {})
    if conf.get("available"):
        hb = conf["hospital_only_baseline"]
        sb = conf["source_only_baseline"]
        story.append(Spacer(1, 0.08 * inch))
        story.append(
            Paragraph(
                f"<b>Hospital Shortcut Warning:</b> Across N="
                f"{conf['total_scans']} canonical scans, source='nih' merges "
                "Belarus (3,500/3,500 TB, 100.0%) and NIH Clinical Center "
                "(3,500/3,500 Normal, 0.0%). A hospital-identity predictor "
                f"without image pixels achieves {fmt_pct(hb['accuracy'])} "
                f"accuracy (AUC {fmt_auc(hb['roc_auc'])}) on pooled test "
                f"data, vs. {fmt_pct(sb['accuracy'])} for grouped source "
                "alone. Pooled metrics overestimate cross-hospital TB "
                "generalization.",
                styles["body"],
            )
        )

    disc = bmeta.get("ui_ensemble_disclosure", {})
    if disc:
        reason = _safe_txt(disc.get("reason", ""))
        story.append(
            Paragraph(
                f"<b>UI Ensemble Disclosure:</b> {reason}",
                styles["body"],
            )
        )


def generate_patient_pdf_report(
    case: CaseResult,
    *,
    case_label: str | None = None,
    metadata_path: Path = BENCHMARK_METADATA_PATH,
) -> bytes:
    """Render structured academic research PDF strictly from CaseResult."""
    sans, sans_b, _, _ = _register_pdf_fonts()
    styles = _build_styles()
    bmeta = load_benchmark_metadata(metadata_path)
    prov = case.provenance
    v = case.verdict
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.62 * inch,
        title=f"TB Research Report - {case_label or prov.filename}",
    )
    story: list[Any] = []

    story.append(
        Paragraph(
            "Tuberculosis Chest Radiograph Research Analysis Report",
            styles["title"],
        )
    )
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(
        Paragraph(
            f"Generated {stamp} | Protocol v2 | Commit "
            f"{case.results_git_commit}",
            styles["subtitle"],
        )
    )

    accent = (
        AMBER
        if v.state == "Indeterminate"
        else (RED if v.state == "Above threshold" else TEAL)
    )
    status_box = Table(
        [
            [
                Paragraph(
                    f"<b>Verdict: {_safe_txt(v.state)}</b> | Ensemble TB "
                    f"score {fmt_pct(v.ensemble_tb_prob)} vs. cutoff "
                    f"{fmt_pct(v.ensemble_cutoff)} ({fmt_pp(v.margin_pp)}) "
                    f"| {v.models_above_cutoff}/{v.total_models} models "
                    f"above own cutoff ({v.models_above_50pct}/"
                    f"{v.total_models} above 50.0%)",
                    styles["ui"],
                )
            ]
        ],
        colWidths=[7.4 * inch],
    )
    status_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, accent),
                ("BOX", (0, 0), (-1, -1), 0.5, HAIRLINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(status_box)
    story.append(Spacer(1, 0.08 * inch))
    story.append(
        Paragraph(
            _safe_txt(case.summary_sentences["headline"]), styles["body"]
        )
    )
    story.append(
        Paragraph(_safe_txt(case.summary_sentences["outcome"]), styles["body"])
    )

    # Section 1: Provenance & Quality Check
    story.append(
        Paragraph(
            "1. Radiograph Provenance & Technical Quality Check", styles["h2"]
        )
    )
    src_str = (
        f"{prov.matched_source} (hospital: {prov.matched_hospital}, match: "
        f"{prov.match_type})"
        if prov.matched_manifest
        else "Unmatched external input"
    )
    lbl_str = (
        f"{prov.effective_known_label} ({prov.known_label_source})"
        if prov.effective_known_label
        else "Unknown"
    )
    prov_rows = [
        ["Field", "Value"],
        ["Filename", Paragraph(_safe_txt(prov.filename), styles["small"])],
        [
            "SHA-256 / pHash",
            Paragraph(f"{prov.sha256} / {prov.phash}", styles["mono"]),
        ],
        [
            "Format / Dimensions / Size",
            f"{prov.file_format} | {prov.width} x {prov.height} px | "
            f"{prov.size_kb:.1f} KB",
        ],
        [
            "Intensity Mean / Std",
            f"{prov.mean_intensity:.2f} / {prov.std_intensity:.2f}",
        ],
        ["Manifest Source", _safe_txt(src_str)],
        ["Known Ground-Truth Label", _safe_txt(lbl_str)],
        [
            "Image Quality Assurance",
            f"{'PASS' if case.iqa_passed else 'FAIL'} ({case.iqa_code})",
        ],
        ["Viewing Orientation", _safe_txt(prov.lr_orientation)],
    ]
    story.append(
        _styled_table(
            prov_rows, [2.1 * inch, 5.3 * inch], sans=sans, sans_b=sans_b
        )
    )
    if prov.legacy_clahe_warning:
        story.append(Spacer(1, 0.05 * inch))
        story.append(
            Paragraph(
                "<b>Contrast Warning:</b> "
                f"{_safe_txt(prov.legacy_clahe_warning)}",
                styles["ui"],
            )
        )

    # Section 2: Per-Model Predictions & Sensitivity
    story.append(
        Paragraph(
            "2. Per-Model Scores, Validation Cutoffs & Outcomes", styles["h2"]
        )
    )
    m_rows: list[list[Any]] = [
        [
            "Model",
            "Raw -> Calibrated (T*)",
            "Own Cutoff (Val Spec)",
            "Call / Split",
            "Outcome vs Label",
            "Warnings",
        ]
    ]
    for m in case.models:
        vspec = (
            fmt_pct(m.val_specificity_at_cutoff)
            if m.val_specificity_at_cutoff is not None
            else "n/a"
        )
        call_word = "Above" if m.above_cutoff else "Below"
        m_rows.append(
            [
                Paragraph(
                    f"<b>{_safe_txt(m.short_title)}</b><br/>"
                    f"{_safe_txt(m.approach_label)}",
                    styles["small"],
                ),
                f"{fmt_pct(m.raw_tb_prob)} -> "
                f"{fmt_pct(m.calibrated_tb_prob)} (T*={m.temperature:.2f})",
                f"{fmt_pct(m.active_cutoff)} ({vspec})",
                f"{call_word} / {m.split_in_model}",
                _safe_txt(m.outcome_vs_known_label),
                Paragraph(
                    _safe_txt("; ".join(m.warning_badges) or "None"),
                    styles["small"],
                ),
            ]
        )
    story.append(
        _styled_table(
            m_rows,
            [
                1.65 * inch,
                1.35 * inch,
                1.05 * inch,
                0.90 * inch,
                0.95 * inch,
                1.50 * inch,
            ],
            sans=sans,
            sans_b=sans_b,
        )
    )
    story.append(Spacer(1, 0.08 * inch))
    chart_png = figure_to_png_bytes(build_model_cutoff_chart(case))
    story.append(
        RLImage(BytesIO(chart_png), width=7.2 * inch, height=2.7 * inch)
    )

    # What-if Ensembles & Alternative Thresholds
    wi_rows = [["Ensemble Formulation", "TB Score", "Cutoff", "Raw Call"]]
    for r in v.what_if_ensembles:
        wi_rows.append(
            [r["Scheme"], r["TB Score"], r["Cutoff"], r["Raw Call"]]
        )
    story.append(Spacer(1, 0.06 * inch))
    story.append(
        _styled_table(
            wi_rows,
            [3.8 * inch, 1.1 * inch, 1.0 * inch, 1.5 * inch],
            sans=sans,
            sans_b=sans_b,
        )
    )
    story.append(PageBreak())

    # Section 3: Explainable AI (Grad-CAM & Neutral-Fill Occlusion)
    story.append(
        Paragraph(
            "3. Explainable AI: Lung-Zone Grad-CAM & Neutral Occlusion",
            styles["h2"],
        )
    )
    story.append(
        Paragraph(
            _safe_txt(case.summary_sentences["xai_limitation"])
            + " "
            + _safe_txt(case.summary_sentences["occlusion_note"]),
            styles["body"],
        )
    )
    for m in case.models:
        fig_xai = build_xai_viewer_figure(
            m,
            show_lung_mask=True,
            show_gradcam=True,
            show_contours=True,
            side_by_side=True,
            cmap_name="viridis",
        )
        img_xai = RLImage(
            BytesIO(figure_to_png_bytes(fig_xai)),
            width=7.0 * inch,
            height=3.1 * inch,
        )
        fig_occ = build_occlusion_chart(m, figsize=(6.8, 2.15))
        img_occ = RLImage(
            BytesIO(figure_to_png_bytes(fig_occ)),
            width=6.6 * inch,
            height=2.1 * inch,
        )
        block = KeepTogether(
            [
                Paragraph(
                    f"<b>{_safe_txt(m.short_title)}</b> | Peak: "
                    f"{_safe_txt(m.zones.peak_region_name)} | Highest Mean "
                    "Lung Zone: "
                    f"{_safe_txt(m.zones.highest_mean_lung_zone_name)} | "
                    f"Inside Lung: {m.zones.inside_lung_fraction*100:.1f}%",
                    styles["ui"],
                ),
                img_xai,
                Paragraph(_safe_txt(m.reasoning_sentence), styles["small"]),
                img_occ,
                Spacer(1, 0.08 * inch),
            ]
        )
        story.append(block)

    # Zone Attribution Matrix
    z_hdr = (
        ["Model"]
        + list(ALL_ATTRIBUTION_REGIONS)
        + ["In-Lung %", "Agree w/ Occ"]
    )
    z_rows: list[list[Any]] = [z_hdr]
    for m in case.models:
        en = m.zones.mean_region_energies
        occ_ag = m.occlusion.agreement_status if m.occlusion else "n/a"
        z_rows.append(
            [m.short_title]
            + [f"{en.get(z, 0.0):.3f}" for z in ALL_ATTRIBUTION_REGIONS]
            + [f"{m.zones.inside_lung_fraction*100:.1f}%", occ_ag]
        )
    story.append(
        _styled_table(
            z_rows,
            [1.60 * inch] + [0.54 * inch] * 7 + [0.85 * inch, 0.90 * inch],
            sans=sans,
            sans_b=sans_b,
        )
    )
    story.append(PageBreak())

    _append_pdf_benchmarks_section(
        story, bmeta, styles, sans=sans, sans_b=sans_b
    )

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_chrome(c, d, case),
        onLaterPages=lambda c, d: _draw_chrome(c, d, case),
    )
    return buf.getvalue()
