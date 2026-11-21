"""Unit tests for visualization and plotting routines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tb_detection_model.visualization.visualize import (
    plot_cam_overlay,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_preprocessing_stages,
    plot_roc_curves,
)


def test_plot_confusion_matrix(tmp_path: Path) -> None:
    cm = [[50, 5], [10, 45]]
    out_path = tmp_path / "cm.png"
    fig = plot_confusion_matrix(cm, output_path=out_path)
    assert isinstance(fig, plt.Figure)
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_plot_confusion_matrix_normalized(tmp_path: Path) -> None:
    cm = np.array([[80, 20], [10, 90]])
    out_path = tmp_path / "cm_norm.png"
    fig = plot_confusion_matrix(cm, normalize=True, output_path=out_path)
    assert isinstance(fig, plt.Figure)
    assert out_path.exists()


def test_plot_roc_curves(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.7, 0.9])
    out_path = tmp_path / "roc.png"
    fig = plot_roc_curves(y_true, y_prob, output_path=out_path)
    assert isinstance(fig, plt.Figure)
    assert out_path.exists()


def test_plot_precision_recall_curves(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.7, 0.9])
    out_path = tmp_path / "pr.png"
    fig = plot_precision_recall_curves(y_true, y_prob, output_path=out_path)
    assert isinstance(fig, plt.Figure)
    assert out_path.exists()


def test_plot_preprocessing_stages(tmp_path: Path) -> None:
    img = np.full((100, 100), 120, dtype=np.uint8)
    mask = np.full((100, 100), 255, dtype=np.uint8)
    out_path = tmp_path / "prep.png"
    fig = plot_preprocessing_stages(
        raw_image=img,
        preprocessed_image=img,
        lung_mask=mask,
        residual=img,
        output_path=out_path,
    )
    assert isinstance(fig, plt.Figure)
    assert out_path.exists()


def test_plot_class_distribution(tmp_path: Path) -> None:
    dist = {
        "train": {"Normal": 100, "TB": 100},
        "val": {"Normal": 20, "TB": 20},
        "test": {"Normal": 20, "TB": 20},
    }
    out_path = tmp_path / "dist.png"
    fig = plot_class_distribution(dist, output_path=out_path)
    assert isinstance(fig, plt.Figure)
    assert out_path.exists()


def test_plot_cam_overlay(tmp_path: Path) -> None:
    img = np.full((100, 100), 128, dtype=np.uint8)
    cam = np.random.rand(100, 100).astype(np.float32)
    out_path = tmp_path / "overlay.png"
    overlay = plot_cam_overlay(img, cam, output_path=out_path)
    assert isinstance(overlay, np.ndarray)
    assert overlay.shape == (100, 100, 3)
    assert out_path.exists()
