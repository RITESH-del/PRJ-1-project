"""Publication-quality plotting and visualization for TB chest X-ray models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    precision_recall_curve,
    roc_curve,
)

LOGGER = logging.getLogger(__name__)


def plot_confusion_matrix(
    cm: Sequence[Sequence[int | float]] | np.ndarray,
    class_names: Sequence[str] = ("Normal", "TB"),
    output_path: Path | str | None = None,
    normalize: bool = False,
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """Plot confusion matrix with count annotations and color intensity.

    Args:
        cm: 2x2 matrix or array of shape (2, 2).
        class_names: Names for class 0 and 1.
        output_path: Optional path to save image file.
        normalize: Whether to normalize by row (true label).
        title: Title of figure.

    Returns:
        matplotlib Figure object.
    """
    matrix = np.array(cm, dtype=np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0
        )

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="Ground Truth Label",
        xlabel="Predicted Label",
    )

    fmt = ".2f" if normalize else ".0f"
    thresh = matrix.max() / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val > thresh else "black"
            ax.text(
                j,
                i,
                format(val, fmt),
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                weight="bold",
            )

    fig.tight_layout()
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_roc_curves(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    output_path: Path | str | None = None,
    title: str = "Receiver Operating Characteristic (ROC)",
) -> plt.Figure:
    """Plot ROC curve and compute Area Under Curve (AUC).

    Args:
        y_true: True binary labels (0 for Normal, 1 for TB).
        y_prob: Predicted positive-class probabilities.
        output_path: Optional file save path.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    y_t = np.array(y_true)
    y_p = np.array(y_prob)

    fpr, tpr, _ = roc_curve(y_t, y_p)
    roc_auc = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        fpr,
        tpr,
        color="#1f77b4",
        lw=2.5,
        label=f"TB Classifier (AUC = {roc_auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_precision_recall_curves(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    output_path: Path | str | None = None,
    title: str = "Precision-Recall Curve",
) -> plt.Figure:
    """Plot Precision-Recall curve with average precision.

    Args:
        y_true: True binary labels.
        y_prob: Predicted positive-class probabilities.
        output_path: Optional file save path.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    y_t = np.array(y_true)
    y_p = np.array(y_prob)

    prec, rec, _ = precision_recall_curve(y_t, y_p)
    pr_auc = float(auc(rec, prec))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        rec,
        prec,
        color="#2ca02c",
        lw=2.5,
        label=f"TB Classifier (PR-AUC = {pr_auc:.4f})",
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_preprocessing_stages(
    raw_image: np.ndarray,
    preprocessed_image: np.ndarray,
    lung_mask: np.ndarray | None = None,
    residual: np.ndarray | None = None,
    output_path: Path | str | None = None,
) -> plt.Figure:
    """Plot side-by-side progression of chest X-ray image preprocessing.

    Displays raw image, lung segmentation mask, high-pass residual, and CLAHE.

    Args:
        raw_image: Original chest radiograph.
        preprocessed_image: Final processed image.
        lung_mask: Optional segmented lung mask.
        residual: Optional high-pass filter residual.
        output_path: Optional save destination.

    Returns:
        matplotlib Figure object.
    """
    panels = [("Raw Radiograph", raw_image, "gray")]
    if lung_mask is not None:
        panels.append(("Lung Mask ROI", lung_mask, "bone"))
    if residual is not None:
        panels.append(("High-Pass Residual", residual, "magma"))
    panels.append(("Preprocessed CLAHE", preprocessed_image, "gray"))

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (title, img, cmap) in zip(axes, panels):
        if img.ndim == 3 and img.shape[2] == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.axis("off")

    fig.tight_layout()
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_class_distribution(
    distribution: dict[str, dict[str, int]],
    output_path: Path | str | None = None,
    title: str = "Dataset Split Class Distribution",
) -> plt.Figure:
    """Plot grouped bar chart showing TB vs Normal distribution per split.

    Args:
        distribution: Mapping of split -> label -> count.
        output_path: Optional path to save figure.
        title: Chart title.

    Returns:
        matplotlib Figure object.
    """
    splits = sorted(distribution.keys())

    x = np.arange(len(splits))
    width = 0.35

    normal_counts = [distribution[s].get("Normal", 0) for s in splits]
    tb_counts = [distribution[s].get("TB", 0) for s in splits]

    fig, ax = plt.subplots(figsize=(7, 5))
    rects1 = ax.bar(
        x - width / 2, normal_counts, width, label="Normal", color="#4a7bb0"
    )
    rects2 = ax.bar(
        x + width / 2, tb_counts, width, label="TB", color="#d95f02"
    )

    ax.set_ylabel("Number of Chest X-Rays")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits])
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Add count labels on top of bars
    for rects in (rects1, rects2):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_cam_overlay(
    image: np.ndarray,
    cam_mask: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
    output_path: Path | str | None = None,
) -> np.ndarray:
    """Blend Class Activation Map (CAM) heatmap onto chest radiograph.

    Args:
        image: Original grayscale or RGB image.
        cam_mask: 2D float array with values normalized between 0 and 1.
        alpha: Heatmap transparency weight (0.0 to 1.0).
        colormap: OpenCV colormap constant.
        output_path: Optional path to save result image.

    Returns:
        RGB uint8 blended image array.
    """
    if image.ndim == 2:
        base_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 3:
        base_bgr = image
    else:
        base_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    h, w = base_bgr.shape[:2]
    cam_resized = cv2.resize(cam_mask, (w, h))
    cam_norm = np.uint8(255 * np.clip(cam_resized, 0.0, 1.0))
    heatmap = cv2.applyColorMap(cam_norm, colormap)

    blended = cv2.addWeighted(base_bgr, 1.0 - alpha, heatmap, alpha, 0)
    blended_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), blended)

    return blended_rgb
