"""Compatibility shim for ``tb_detection.core.train.trainer`` and registry."""

from __future__ import annotations

from tb_detection.core.models.registry import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    DenseNet121Classifier,
    TimmClassifier,
    TorchXRayVisionClassifier,
    build_model,
    is_densenet_model,
    is_timm_model,
    is_xrv_model,
    load_flexible_backbone_state_dict,
)
from tb_detection.core.train.trainer import (
    EarlyStopping,
    FocalLoss,
    TBDataset,
    TrainConfig,
    _setup_optimizer,
    compute_class_weights,
    get_device,
    main,
    train_model,
    train_one_epoch,
    validate_epoch,
    validate_epoch_with_auc,
)

__all__ = [
    "DenseNet121Classifier",
    "EarlyStopping",
    "FocalLoss",
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "TBDataset",
    "TimmClassifier",
    "TorchXRayVisionClassifier",
    "TrainConfig",
    "_setup_optimizer",
    "build_model",
    "compute_class_weights",
    "get_device",
    "is_densenet_model",
    "is_timm_model",
    "is_xrv_model",
    "load_flexible_backbone_state_dict",
    "main",
    "train_model",
    "train_one_epoch",
    "validate_epoch",
    "validate_epoch_with_auc",
]

if __name__ == "__main__":
    main()
