"""Compatibility shim for ``tb_detection.core.eval.metrics`` & registry."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from tb_detection.core.eval.metrics import (
    compute_metrics,
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
    predict_image,
    recompute_metrics_from_predictions,
    save_evaluation_report,
    save_predictions_csv,
)
from tb_detection.core.eval.thresholds import find_clinical_operating_threshold
from tb_detection.core.models.registry import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    _inspect_directory_config,
    _load_from_directory,
    _load_from_file,
    is_hf_identifier,
    load_from_huggingface,
    load_trained_model as _core_load_trained_model,
    pull_model_from_huggingface,
)


def load_trained_model(
    model_path_or_dir: Path | str | None = None,
    model_name: str = "facebook/dinov2-small",
    device: torch.device | None = None,
    hf_model: str | None = None,
    hf_token: str | None = None,
    revision: str | None = None,
) -> nn.Module:
    """Load model weights from checkpoint, directory, or Hugging Face."""
    if hf_model:
        return load_from_huggingface(
            hf_model,
            device=device,
            token=hf_token,
            revision=revision,
        )
    if model_path_or_dir is not None and is_hf_identifier(
        str(model_path_or_dir)
    ):
        return load_from_huggingface(
            str(model_path_or_dir),
            device=device,
            token=hf_token,
            revision=revision,
        )
    return _core_load_trained_model(
        model_path_or_dir=model_path_or_dir,
        model_name=model_name,
        device=device,
        hf_model=hf_model,
        hf_token=hf_token,
        revision=revision,
    )


__all__ = [
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "_inspect_directory_config",
    "_load_from_directory",
    "_load_from_file",
    "compute_metrics",
    "evaluate_model",
    "find_clinical_operating_threshold",
    "is_hf_identifier",
    "load_from_huggingface",
    "load_trained_model",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_training_curves",
    "predict_image",
    "pull_model_from_huggingface",
    "recompute_metrics_from_predictions",
    "save_evaluation_report",
    "save_predictions_csv",
]
