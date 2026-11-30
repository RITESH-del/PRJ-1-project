"""Compatibility shim for ``tb_detection.core.eval.explainability``."""

from tb_detection.core.eval.explainability import *  # noqa: F401, F403
from tb_detection.core.eval.explainability import (  # noqa: F401
    _resolve_quadrant_info,
    _tensor_to_display_image,
)
