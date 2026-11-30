"""Tests for DANN + FDA domain-invariant LOHO training pipeline."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from scripts.train_dann_fda_loho import (
    LOHODataset,
    _build_target_reference_pool,
    _create_backbone_and_dann,
    _load_split_records,
    _lock_threshold_from_val,
    _sample_balanced_subset,
)


@pytest.fixture
def synthetic_loho_dir(tmp_path: Path) -> Path:
    """Create a minimal synthetic LOHO directory structure with manifest."""
    manifest_file = tmp_path / "manifest.csv"
    records: list[dict[str, str]] = []

    for split in ("train", "val", "test"):
        for label in ("TB", "Normal"):
            split_dir = tmp_path / split / label
            split_dir.mkdir(parents=True, exist_ok=True)
            for i in range(4):
                fname = f"{split}_{label}_{i}.png"
                img_path = split_dir / fname
                # Create synthetic CXR with lung shapes
                img = np.full((128, 128), 50, dtype=np.uint8)
                cv2.ellipse(
                    img, (64, 70), (50, 55), 0, 0, 360, 140, -1
                )
                cv2.ellipse(
                    img, (42, 60), (18, 35), 0, 0, 360, 60, -1
                )
                cv2.ellipse(
                    img, (86, 60), (18, 35), 0, 0, 360, 60, -1
                )
                cv2.imwrite(str(img_path), img)

                src = "shenzen" if split == "test" else "nih"
                records.append(
                    {
                        "filename": f"{split}/{label}/{fname}",
                        "label": label,
                        "split": split,
                        "source": src,
                        "hospital": src,
                        "patient_id": f"pt_{split}_{i}",
                    }
                )

    with open(manifest_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "label",
                "split",
                "source",
                "hospital",
                "patient_id",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    return tmp_path


def test_load_split_records(synthetic_loho_dir: Path) -> None:
    """Verify loading manifest records by split name."""
    manifest_path = synthetic_loho_dir / "manifest.csv"
    train_recs = _load_split_records(manifest_path, "train")
    val_recs = _load_split_records(manifest_path, "val")
    test_recs = _load_split_records(manifest_path, "test")

    assert len(train_recs) == 8
    assert len(val_recs) == 8
    assert len(test_recs) == 8
    assert all(r["split"] == "train" for r in train_recs)
    assert all(r["source"] == "shenzen" for r in test_recs)


def test_sample_balanced_subset() -> None:
    """Verify balanced subset sampling for smoke tests."""
    records: list[dict[str, Any]] = [
        {"label": "TB", "id": 1},
        {"label": "TB", "id": 2},
        {"label": "Normal", "id": 3},
        {"label": "Normal", "id": 4},
        {"label": "Normal", "id": 5},
    ]
    sampled = _sample_balanced_subset(records, n_per_class=1)
    assert len(sampled) == 2
    assert sum(1 for r in sampled if r["label"] == "TB") == 1
    assert sum(1 for r in sampled if r["label"] == "Normal") == 1


def test_loho_dataset_lung_segmentation(synthetic_loho_dir: Path) -> None:
    """Verify LOHODataset applies lung segmentation and returns 3-ch tensor."""
    manifest_path = synthetic_loho_dir / "manifest.csv"
    recs = _load_split_records(manifest_path, "train")
    ds = LOHODataset(
        recs, synthetic_loho_dir, target_size=128, is_training=False
    )

    tensor, label, domain_id, path = ds[0]
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 128, 128)
    assert tensor.dtype == torch.float32
    assert label in (0, 1)
    assert domain_id == 0  # source domain for NIH
    assert Path(path).exists()


def test_build_target_reference_pool(synthetic_loho_dir: Path) -> None:
    """Verify building reference pool from target domain records."""
    manifest_path = synthetic_loho_dir / "manifest.csv"
    test_recs = _load_split_records(manifest_path, "test")
    refs = _build_target_reference_pool(
        test_recs, synthetic_loho_dir, target_size=128, max_refs=4
    )

    assert len(refs) == 4
    for ref in refs:
        assert isinstance(ref, torch.Tensor)
        assert ref.shape == (3, 128, 128)


def test_create_backbone_and_dann() -> None:
    """Verify DANNModel construction with timm ResNet18 backbone."""
    device = torch.device("cpu")
    model = _create_backbone_and_dann(
        "resnet18", pretrained=False, device=device
    )

    dummy = torch.randn(2, 3, 128, 128)
    out = model(dummy, alpha=0.5)

    assert out.task_logits.shape == (2, 2)
    assert out.domain_logits.shape == (2, 2)
    assert out.features.shape == (2, 512)


def test_lock_threshold_from_val() -> None:
    """Verify threshold locking on validation predictions using Youden's J."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    locked = _lock_threshold_from_val(y_true, y_prob)

    assert 0.20 <= locked <= 0.80
    assert isinstance(locked, float)
