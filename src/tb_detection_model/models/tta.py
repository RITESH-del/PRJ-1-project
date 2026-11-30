"""Compatibility shim for ``tb_detection.core.models.tta``."""

from tb_detection.core.models.tta import (
    TTAConfig,
    generate_tta_views,
    predict_batch_with_tta,
)

__all__ = ["TTAConfig", "generate_tta_views", "predict_batch_with_tta"]
