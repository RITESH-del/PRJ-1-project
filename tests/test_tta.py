"""Unit tests for multi-scale and multi-crop Test-Time Augmentation (TTA)."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typer.testing import CliRunner

from tb_detection_model.cli import app
from tb_detection_model.models.predict_model import (
    evaluate_model,
    predict_image,
)
from tb_detection_model.models.tta import (
    TTAConfig,
    generate_tta_views,
    predict_batch_with_tta,
)

RUNNER = CliRunner()


class DummyClassificationModel(nn.Module):
    """Simple deterministic mock model for testing TTA inference."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(4, num_classes)

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = pixel_values if pixel_values is not None else images
        if x is None:
            raise ValueError("Input tensor required")
        h = self.pool(torch.relu(self.conv(x)))
        logits = self.fc(h.flatten(1))
        return logits


@pytest.fixture
def dummy_dataset_dir(tmp_path: Path) -> Path:
    """Create minimal processed dataset directory."""
    root = tmp_path / "processed"
    for split in ("train", "val", "test"):
        for label in ("TB", "Normal"):
            folder = root / split / label
            folder.mkdir(parents=True)
            for i in range(2):
                img = np.full((224, 224), 110 + i * 15, dtype=np.uint8)
                cv2.imwrite(str(folder / f"img_{i}.png"), img)
    return root


def test_tta_config_defaults() -> None:
    """Test default TTA configuration settings."""
    cfg = TTAConfig()
    assert cfg.scales == (480, 518, 560)
    assert cfg.hflip is True
    assert cfg.multi_crop is False
    assert cfg.num_views == 6


def test_tta_config_custom_views() -> None:
    """Test view counts under different scale and crop settings."""
    # 2 views: canonical + horizontal flip
    cfg_2view = TTAConfig(scales=(518,), hflip=True, multi_crop=False)
    assert cfg_2view.num_views == 2

    # 3 views: canonical across 3 scales without flip
    cfg_3view = TTAConfig(
        scales=(480, 518, 560), hflip=False, multi_crop=False
    )
    assert cfg_3view.num_views == 3

    # 12 views: multi-scale center crop with flip
    cfg_center = TTAConfig(
        scales=(480, 518, 560),
        hflip=True,
        multi_crop=True,
        crop_mode="center",
    )
    assert cfg_center.num_views == 12

    # 36 views: multi-scale five crop with flip
    cfg_five = TTAConfig(
        scales=(480, 518, 560),
        hflip=True,
        multi_crop=True,
        crop_mode="five_crop",
    )
    assert cfg_five.num_views == 36


def test_generate_tta_views_shapes_and_tags() -> None:
    """Test generated tensor dimensions and view tagging."""
    tensor = torch.randn(2, 3, 518, 518)
    cfg = TTAConfig(scales=(480, 518, 560), hflip=True, multi_crop=False)
    views = generate_tta_views(tensor, cfg)
    assert len(views) == 6

    expected_tags = [
        "scale_480_canonical",
        "scale_480_hflip",
        "scale_518_canonical",
        "scale_518_hflip",
        "scale_560_canonical",
        "scale_560_hflip",
    ]
    for (v_tensor, tag), expected_tag in zip(views, expected_tags):
        assert tag == expected_tag
        scale = int(tag.split("_")[1])
        assert v_tensor.shape == (2, 3, scale, scale)

    # Check that hflip view is horizontally mirrored
    v_canon, _ = views[0]
    v_flip, _ = views[1]
    assert torch.allclose(v_flip, torch.flip(v_canon, dims=[-1]))


def test_predict_batch_with_tta_smoke() -> None:
    """Test TTA batch inference output probabilities and metadata."""
    model = DummyClassificationModel(num_classes=2)
    images = torch.randn(2, 3, 518, 518)
    cfg = TTAConfig(scales=(480, 518, 560), hflip=True, multi_crop=False)

    probs, meta = predict_batch_with_tta(model, images, config=cfg)
    assert probs.shape == (2, 2)
    # Check probabilities sum to 1
    assert torch.allclose(
        probs.sum(dim=-1), torch.ones(2), atol=1e-5
    )

    assert meta["enabled"] is True
    assert meta["num_views"] == 6
    assert meta["scales"] == [480, 518, 560]
    assert meta["hflip"] is True
    assert meta["uncertainty_std"] >= 0.0
    assert len(meta["view_details"]) == 6


def test_predict_batch_with_tta_geom_mean() -> None:
    """Test TTA batch inference with geometric mean aggregation."""
    model = DummyClassificationModel(num_classes=2)
    images = torch.randn(2, 3, 518, 518)
    cfg = TTAConfig(
        scales=(480, 518), hflip=True, aggregation="geom_mean"
    )

    probs, meta = predict_batch_with_tta(model, images, config=cfg)
    assert probs.shape == (2, 2)
    assert torch.allclose(
        probs.sum(dim=-1), torch.ones(2), atol=1e-5
    )


def test_predict_image_with_and_without_tta(
    dummy_dataset_dir: Path,
) -> None:
    """Test predict_image with TTA enabled vs disabled."""
    model = DummyClassificationModel(num_classes=2)
    img_path = dummy_dataset_dir / "val" / "TB" / "img_0.png"

    # 1. Standard prediction without TTA
    res_no_tta = predict_image(model, img_path, use_tta=False)
    assert "label" in res_no_tta
    assert "probability" in res_no_tta
    assert "tta" not in res_no_tta

    # 2. Prediction with multi-scale TTA
    res_tta = predict_image(
        model,
        img_path,
        use_tta=True,
        tta_scales=(480, 518, 560),
        tta_hflip=True,
    )
    assert "label" in res_tta
    assert "probability" in res_tta
    assert "tta" in res_tta
    assert res_tta["tta"]["enabled"] is True
    assert res_tta["tta"]["num_views"] == 6
    assert res_tta["tta"]["scales"] == [480, 518, 560]
    assert len(res_tta["tta"]["view_details"]) == 6


def test_evaluate_model_with_tta() -> None:
    """Test evaluate_model with TTA enabled over DataLoader."""
    model = DummyClassificationModel(num_classes=2)
    x = torch.randn(4, 3, 518, 518)
    y = torch.tensor([0, 1, 0, 1])
    ds = TensorDataset(x, y, x)
    loader = DataLoader(ds, batch_size=2)

    device = torch.device("cpu")
    metrics, y_true, y_pred, y_prob = evaluate_model(
        model,
        loader,
        device=device,
        use_tta=True,
        tta_scales=(480, 518, 560),
        tta_hflip=True,
    )

    assert "accuracy" in metrics
    assert "roc_auc" in metrics
    assert "tta" in metrics
    assert metrics["tta"]["enabled"] is True
    assert metrics["tta"]["num_views"] == 6
    assert len(y_true) == 4
    assert len(y_pred) == 4
    assert len(y_prob) == 4


def test_cli_predict_with_tta(
    dummy_dataset_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test CLI model predict with --tta and --json."""
    model = DummyClassificationModel(num_classes=2)
    img_path = dummy_dataset_dir / "val" / "TB" / "img_0.png"

    monkeypatch.setattr(
        "tb_detection_model.cli.load_trained_model",
        lambda **kwargs: model,
    )

    result = RUNNER.invoke(
        app,
        [
            "model",
            "predict",
            "--image",
            str(img_path),
            "--tta",
            "--tta-scales",
            "480",
            "--tta-scales",
            "518",
            "--json",
        ],
    )
    assert result.exit_code == 0
    assert '"tta":' in result.output
    assert '"num_views": 4' in result.output


def test_cli_evaluate_with_tta(
    dummy_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test CLI model evaluate with --tta."""
    model = DummyClassificationModel(num_classes=2)

    monkeypatch.setattr(
        "tb_detection_model.cli.load_trained_model",
        lambda **kwargs: model,
    )

    report_dir = tmp_path / "reports"
    result = RUNNER.invoke(
        app,
        [
            "model",
            "evaluate",
            "--data-dir",
            str(dummy_dataset_dir),
            "--report-dir",
            str(report_dir),
            "--split",
            "val",
            "--tta",
            "--tta-scales",
            "480",
            "--tta-scales",
            "518",
        ],
    )
    assert result.exit_code == 0
    assert '"num_views": 4' in result.output
    assert (report_dir / "metrics_val.json").is_file()
