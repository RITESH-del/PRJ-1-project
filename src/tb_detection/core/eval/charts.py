"""Unified Matplotlib visualization module for UI and PDF report.

Uses bundled SIL OFL Source Sans 3 fonts, colorblind-safe clinical tones,
non-overlapping margin calculations, perceptually uniform Grad-CAM colormaps
with explicit 'Relative attribution (0 to 1)' colorbars, and consistent units.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tb_detection.core.eval.case_result import (  # noqa: E402
    LUNG_ZONE_CODES,
    CaseResult,
    ModelCaseResult,
)

PALETTE_INK = "#1F2933"
PALETTE_SLATE = "#52606D"
PALETTE_HAIRLINE = "#CBD2D9"
PALETTE_NAVY = "#1F3A5F"
PALETTE_RED = "#B42318"
PALETTE_TEAL = "#0F766E"
PALETTE_AMBER = "#B7791F"
PALETTE_BG = "#FFFFFF"

FONTS_DIR = Path(__file__).resolve().parents[4] / "static" / "fonts"
_FONTS_REGISTERED = False


def ensure_matplotlib_fonts() -> str:
    """Register bundled Source Sans 3 fonts locally without network access."""
    global _FONTS_REGISTERED
    if not _FONTS_REGISTERED and FONTS_DIR.is_dir():
        for fname in (
            "SourceSans3-Regular.ttf",
            "SourceSans3-SemiBold.ttf",
            "SourceSans3-Bold.ttf",
            "IBMPlexMono-Regular.ttf",
        ):
            fpath = FONTS_DIR / fname
            if fpath.is_file():
                fm.fontManager.addfont(str(fpath))
        _FONTS_REGISTERED = True

    avail = {f.name for f in fm.fontManager.ttflist}
    family = "Source Sans 3" if "Source Sans 3" in avail else "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": family,
            "axes.edgecolor": PALETTE_HAIRLINE,
            "axes.linewidth": 0.8,
            "xtick.color": PALETTE_INK,
            "ytick.color": PALETTE_INK,
            "text.color": PALETTE_INK,
        }
    )
    return family


def figure_to_png_bytes(fig: matplotlib.figure.Figure) -> bytes:
    """Render Matplotlib figure to high-DPI PNG bytes and close handle."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def build_model_cutoff_chart(case: CaseResult) -> matplotlib.figure.Figure:
    """Render per-model calibrated TB score dot vs own cutoff tick (A11)."""
    ensure_matplotlib_fonts()
    models = case.models
    labels = [m.short_title for m in models] + ["Ensemble (heuristic weight)"]
    scores = [m.calibrated_tb_prob * 100.0 for m in models] + [
        case.verdict.ensemble_tb_prob * 100.0
    ]
    cutoffs = [m.active_cutoff * 100.0 for m in models] + [
        case.verdict.ensemble_cutoff * 100.0
    ]
    colors_list: list[str] = [
        PALETTE_RED if m.above_cutoff else PALETTE_TEAL for m in models
    ]
    if case.verdict.state == "Indeterminate":
        colors_list.append(PALETTE_AMBER)
    elif case.verdict.state == "Above threshold":
        colors_list.append(PALETTE_RED)
    else:
        colors_list.append(PALETTE_TEAL)

    fig, ax = plt.subplots(figsize=(8.8, 3.3), dpi=160)
    fig.patch.set_facecolor(PALETTE_BG)
    ax.set_facecolor(PALETTE_BG)
    y_pos = np.arange(len(labels))

    ax.axvline(50.0, color=PALETTE_HAIRLINE, linestyle=":", linewidth=1.1)
    for idx, (y, sc, tau, col) in enumerate(
        zip(y_pos, scores, cutoffs, colors_list)
    ):
        ax.hlines(y, 0.0, 100.0, color="#EEF2F6", linewidth=2.2, zorder=1)
        ax.hlines(y, 0.0, sc, color=col, linewidth=2.8, alpha=0.35, zorder=2)
        ax.plot(
            [tau, tau],
            [y - 0.25, y + 0.25],
            color=PALETTE_NAVY,
            linewidth=2.2,
            zorder=4,
            label="Model own cutoff (tau)" if idx == 0 else None,
        )
        ax.scatter(
            [sc],
            [float(y)],
            color=col,
            s=68,
            edgecolors=PALETTE_INK,
            linewidths=0.7,
            zorder=5,
        )
        ax.text(
            102.5,
            float(y),
            f"Score {sc:.1f}%  |  Cutoff {tau:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
            color=PALETTE_INK,
        )

    ax.axhline(len(models) - 0.5, color=PALETTE_HAIRLINE, linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8, color=PALETTE_INK)
    ax.invert_yaxis()
    ax.set_xlim(-2.0, 142.0)
    ax.set_xticks([0, 20, 40, 50, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "50%", "60%", "80%", "100%"])
    ax.set_xlabel("Calibrated TB score (%)", fontsize=9.0, color=PALETTE_INK)
    ax.set_title(
        "Per-model calibrated TB score (dot) vs. validation cutoff (tick)",
        fontsize=9.8,
        fontweight="bold",
        loc="left",
        pad=24,
        color=PALETTE_INK,
    )
    ax.plot([], [], "o", color=PALETTE_RED, label="Above cutoff")
    ax.plot([], [], "o", color=PALETTE_TEAL, label="Below cutoff")
    if case.verdict.state == "Indeterminate":
        ax.plot([], [], "o", color=PALETTE_AMBER, label="Indeterminate")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=4,
        frameon=False,
        fontsize=8.0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.6)
    fig.tight_layout()
    return fig


def build_occlusion_chart(
    model: ModelCaseResult, *, figsize: tuple[float, float] = (7.2, 2.7)
) -> matplotlib.figure.Figure:
    """Render 6-zone lung occlusion sensitivity chart."""
    ensure_matplotlib_fonts()
    fig, ax = plt.subplots(figsize=figsize, dpi=160)
    fig.patch.set_facecolor(PALETTE_BG)
    ax.set_facecolor(PALETTE_BG)
    occ = model.occlusion
    if occ is None:
        ax.text(0.5, 0.5, "Occlusion not computed", ha="center", va="center")
        ax.axis("off")
        return fig

    zones = list(LUNG_ZONE_CODES)
    vals = [float(occ.deltas_pp.get(z, 0.0)) for z in zones]
    cols = [PALETTE_NAVY if v < 0 else PALETTE_AMBER for v in vals]
    y_pos = np.arange(len(zones))
    bars = ax.barh(y_pos, vals, color=cols, height=0.52)
    ax.axvline(0.0, color=PALETTE_SLATE, linewidth=1.0)
    ax.invert_yaxis()

    min_v = min(min(vals), -1.0)
    max_v = max(max(vals), 1.0)
    span = max(max_v - min_v, 4.0)
    pad_l = 0.28 * span
    pad_r = 0.28 * span
    ax.set_xlim(min_v - pad_l, max_v + pad_r)

    for bar, v in zip(bars, vals):
        offset = 0.03 * span
        x_txt = v + offset if v >= 0 else v - offset
        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.1f} pp",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8.2,
            color=PALETTE_INK,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(zones, fontsize=8.8)
    ax.set_xlabel(
        "Delta = P(masked) - P(original) (pp)",
        fontsize=8.8,
        color=PALETTE_INK,
    )
    ax.set_title(
        f"Neutral-fill lung occlusion: {model.short_title}",
        fontsize=9.4,
        fontweight="bold",
        loc="left",
        color=PALETTE_INK,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.6)
    fig.tight_layout()
    return fig


def build_xai_viewer_figure(
    model: ModelCaseResult,
    *,
    show_lung_mask: bool = True,
    show_gradcam: bool = True,
    show_contours: bool = True,
    side_by_side: bool = True,
    opacity: float = 0.45,
    cmap_name: str = "viridis",
) -> matplotlib.figure.Figure:
    """Render side-by-side unmodified X-ray and perceptual Grad-CAM overlay."""
    ensure_matplotlib_fonts()
    gray = model.input_preview_gray
    h, w = gray.shape[:2]
    cam_src = (
        np.asarray(
            cv2.resize(
                model.cam_heatmap, (w, h), interpolation=cv2.INTER_LINEAR
            ),
            dtype=np.float32,
        )
        if model.cam_heatmap is not None
        else np.zeros((h, w), dtype=np.float32)
    )
    cam: np.ndarray = np.clip(cam_src, 0.0, None)
    cam_max = float(cam.max())
    if cam_max > 0.0:
        cam = np.asarray(cam / cam_max, dtype=np.float32)

    if side_by_side:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.2, 4.1), dpi=150)
    else:
        fig, ax_r = plt.subplots(1, 1, figsize=(5.4, 4.1), dpi=150)
        ax_l = None
    fig.patch.set_facecolor(PALETTE_BG)

    if ax_l is not None:
        ax_l.imshow(gray, cmap="gray", vmin=0, vmax=255)
        ax_l.set_title(
            f"Unmodified input ({w}x{h})", fontsize=9.2, color=PALETTE_INK
        )
        ax_l.axis("off")

    ax_r.imshow(gray, cmap="gray", vmin=0, vmax=255)
    im = None
    if show_gradcam:
        im = ax_r.imshow(
            cam,
            cmap=cmap_name,
            vmin=0.0,
            vmax=1.0,
            alpha=float(np.clip(opacity, 0.1, 0.85)),
        )
    if show_lung_mask and model.lung_mask is not None:
        lm = (
            cv2.resize(
                model.lung_mask, (w, h), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        ax_r.contour(
            lm.astype(float), levels=[0.5], colors=["#38BDF8"], linewidths=1.1
        )
    if show_contours and model.lung_mask is not None:
        lm = (
            cv2.resize(
                model.lung_mask, (w, h), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        cam_in = np.where(lm, cam, 0.0)
        if float(cam_in.max()) > 0.25:
            thr = max(0.25, float(np.quantile(cam_in[lm], 0.85)))
            ax_r.contour(
                cam_in, levels=[thr], colors=["#F59E0B"], linewidths=1.3
            )

    px, py = model.zones.peak_coords
    ax_r.scatter(
        [px],
        [py],
        s=48,
        c="#FFFFFF",
        edgecolors=PALETTE_RED,
        linewidths=1.4,
        zorder=6,
    )
    ax_r.set_title(
        f"{model.short_title} | Peak ({px}, {py}) in "
        f"{model.zones.peak_region}",
        fontsize=9.2,
        color=PALETTE_INK,
    )
    ax_r.axis("off")

    if im is not None:
        cbar = fig.colorbar(im, ax=ax_r, fraction=0.046, pad=0.03)
        cbar.set_label(
            "Relative attribution (0 to 1)", fontsize=8.0, color=PALETTE_INK
        )
        cbar.ax.tick_params(labelsize=7.5)

    fig.tight_layout()
    return fig


def build_reliability_chart(
    rep_meta: dict[str, Any],
    *,
    title: str,
) -> matplotlib.figure.Figure:
    """Render before/after calibration reliability curve."""
    ensure_matplotlib_fonts()
    fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=150)
    fig.patch.set_facecolor(PALETTE_BG)
    ax.set_facecolor(PALETTE_BG)

    bins = rep_meta.get("calibration_bins", {})
    before = [b for b in bins.get("before", []) if b.get("count", 0) > 0]
    after = [b for b in bins.get("after", []) if b.get("count", 0) > 0]

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=PALETTE_SLATE,
        linewidth=1.0,
        label="Perfect calibration",
    )
    if before:
        ax.plot(
            [b["mean_prob"] for b in before],
            [b["empirical_pos"] for b in before],
            marker="s",
            linestyle=":",
            color=PALETTE_AMBER,
            linewidth=1.5,
            label="Before scaling",
        )
    if after:
        ax.plot(
            [b["mean_prob"] for b in after],
            [b["empirical_pos"] for b in after],
            marker="o",
            linestyle="-",
            color=PALETTE_NAVY,
            linewidth=1.8,
            label="After scaling",
        )

    cal = rep_meta.get("calibration", {})
    ece_b = cal.get("ece_before", 0.0)
    ece_a = cal.get("ece_after", 0.0)
    ax.set_xlabel("Mean predicted TB score", fontsize=8.6)
    ax.set_ylabel("Observed TB fraction", fontsize=8.6)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(
        f"{title} (ECE {ece_b:.3f} -> {ece_a:.3f})",
        fontsize=9.0,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#E2E8F0", linewidth=0.5)
    fig.tight_layout()
    return fig
