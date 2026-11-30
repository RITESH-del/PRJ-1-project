"""Anatomical explainability and Grad-CAM for chest radiograph review.

Provides Gradient-weighted Class Activation Mapping (Grad-CAM) tailored for
clinical thoracic review across Vision Transformer (DINOv2) and Convolutional
(ConvNeXt, DenseNet121) backbones. Blends saliency heatmaps onto normalized
radiographs and localizes anatomical lung quadrants (RUZ, RLZ, LUZ, LLZ).
"""

from __future__ import annotations

import logging
import math
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)

CLASS_NAMES: dict[int, str] = {0: "Normal", 1: "TB"}

QUADRANT_NAMES: dict[str, str] = {
    "RUZ": "Right Upper Zone (Apical)",
    "RLZ": "Right Lower Zone (Basilar)",
    "LUZ": "Left Upper Zone (Apical)",
    "LLZ": "Left Lower Zone (Basilar)",
}


class CamOverlayResult(NamedTuple):
    """Container for blended visualization and anatomical metadata."""

    overlay: np.ndarray
    metadata: dict[str, Any]


def _tensor_to_display_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor to a 2D uint8 grayscale image for visual display.

    Parameters
    ----------
    tensor : torch.Tensor
        Input image tensor of shape (H, W), (C, H, W), or (B, C, H, W).

    Returns
    -------
    np.ndarray
        Grayscale uint8 array of shape (H, W) scaled between 0 and 255.
    """
    t = tensor.detach().cpu().float()
    if t.ndim == 4:
        t = t[0]
    if t.ndim == 3:
        t = t[0]

    arr = t.numpy()
    min_v = float(arr.min())
    max_v = float(arr.max())
    if max_v > min_v:
        arr_norm = (arr - min_v) / (max_v - min_v)
    else:
        arr_norm = np.zeros_like(arr)

    return np.clip(arr_norm * 255.0, 0, 255).astype(np.uint8)


def _resolve_quadrant_info(
    norm_x: float, norm_y: float
) -> tuple[str, str, str, str]:
    """Determine clinical quadrant code and anatomical descriptions.

    In radiological convention, the patient faces the observer:
    - Viewer's left (norm_x < 0.5) corresponds to the patient's Right lung.
    - Viewer's right (norm_x >= 0.5) corresponds to the patient's Left lung.
    - Superior half (norm_y < 0.5) corresponds to the Upper / Apical zone.
    - Inferior half (norm_y >= 0.5) corresponds to the Lower / Basilar zone.
    """
    is_right = norm_x < 0.5
    is_upper = norm_y < 0.5

    if is_right and is_upper:
        code = "RUZ"
    elif is_right and not is_upper:
        code = "RLZ"
    elif not is_right and is_upper:
        code = "LUZ"
    else:
        code = "LLZ"

    lung = "Right" if is_right else "Left"
    zone = "Upper (Apical)" if is_upper else "Lower (Basilar)"
    return code, QUADRANT_NAMES[code], lung, zone


def _compute_quadrant_energies(cam: np.ndarray) -> dict[str, float]:
    """Calculate mean activation density across the four lung quadrants."""
    h, w = cam.shape
    mid_y, mid_x = h // 2, w // 2

    ruz_energy = float(np.mean(cam[:mid_y, :mid_x]))
    rlz_energy = float(np.mean(cam[mid_y:, :mid_x]))
    luz_energy = float(np.mean(cam[:mid_y, mid_x:]))
    llz_energy = float(np.mean(cam[mid_y:, mid_x:]))

    return {
        "RUZ": round(ruz_energy, 4),
        "RLZ": round(rlz_energy, 4),
        "LUZ": round(luz_energy, 4),
        "LLZ": round(llz_energy, 4),
    }


def _compute_anatomical_metadata(
    cam: np.ndarray,
    target_class: int,
    prob_tb: float,
    predicted_class: int,
) -> dict[str, Any]:
    """Assemble anatomical localization and clinical metadata."""
    h, w = cam.shape
    peak_y, peak_x = np.unravel_index(np.argmax(cam), cam.shape)
    norm_x = float(peak_x) / max(w - 1, 1)
    norm_y = float(peak_y) / max(h - 1, 1)

    code, desc, lung, zone = _resolve_quadrant_info(norm_x, norm_y)
    quad_energies = _compute_quadrant_energies(cam)

    return {
        "target_class": target_class,
        "target_label": CLASS_NAMES.get(target_class, str(target_class)),
        "predicted_class": predicted_class,
        "predicted_label": CLASS_NAMES.get(
            predicted_class, str(predicted_class)
        ),
        "tb_probability": round(float(prob_tb), 5),
        "peak_coordinates": (int(peak_x), int(peak_y)),
        "peak_coordinates_normalized": (round(norm_x, 4), round(norm_y, 4)),
        "quadrant_code": code,
        "anatomical_quadrant": desc,
        "lung_field": lung,
        "zone": zone,
        "quadrant_energies": quad_energies,
        "mean_activation": round(float(np.mean(cam)), 4),
        "max_activation": round(float(np.max(cam)), 4),
        "heatmap_raw": cam.astype(np.float32),
    }


def _find_module_by_name(model: nn.Module, target_name: str) -> nn.Module:
    """Find a sub-module in model by dot-separated name."""
    for name, module in model.named_modules():
        if name == target_name:
            return module
    raise ValueError(f"Module '{target_name}' not found in model.")


def _find_last_conv_layer(model: nn.Module) -> nn.Module | None:
    """Find the last convolutional or normalization layer in a model."""
    last_mod = None
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
            last_mod = module
    return last_mod


def resolve_target_layer(
    model: nn.Module,
    target_layer: nn.Module | str | None = None,
) -> tuple[nn.Module, str]:
    """Identify the target layer module and architecture type for Grad-CAM.

    Parameters
    ----------
    model : nn.Module
        PyTorch classification model.
    target_layer : nn.Module or str or None
        Explicit layer module or named path. If None, auto-detected.

    Returns
    -------
    tuple[nn.Module, str]
        Target module and architecture type ('vit' or 'cnn').
    """
    if isinstance(target_layer, str):
        return _find_module_by_name(model, target_layer), "cnn"
    if isinstance(target_layer, nn.Module):
        arch = "vit" if "Layer" in type(target_layer).__name__ else "cnn"
        return target_layer, arch

    # Auto-detect DINOv2 / ViT
    if hasattr(model, "dinov2") and hasattr(model.dinov2, "encoder"):
        encoder: Any = model.dinov2.encoder
        return encoder.layer[-1], "vit"

    # Auto-detect DenseNet121 wrapper
    if hasattr(model, "densenet") and hasattr(model.densenet, "features"):
        features: Any = model.densenet.features
        return features.norm5, "cnn"

    # Auto-detect timm ConvNeXt
    if hasattr(model, "model") and hasattr(model.model, "stages"):
        inner: Any = model.model
        return inner.stages[-1], "cnn"

    # Fallback to last convolutional layer
    last_conv = _find_last_conv_layer(model)
    if last_conv is not None:
        return last_conv, "cnn"

    raise ValueError(
        "Could not automatically detect target feature layer for Grad-CAM."
    )


def _compute_vit_cam(
    acts: torch.Tensor,
    grads: torch.Tensor,
    target_size: tuple[int, int],
) -> np.ndarray:
    """Compute Grad-CAM for Vision Transformer patch tokens."""
    # Remove CLS token at index 0
    patch_acts = acts[:, 1:, :]
    patch_grads = grads[:, 1:, :]

    b, n, d = patch_acts.shape
    h_in, w_in = target_size
    grid_h = h_in // 14 if h_in >= 14 else int(math.sqrt(n))
    grid_w = w_in // 14 if w_in >= 14 else int(math.sqrt(n))
    if grid_h * grid_w != n:
        grid_h = grid_w = int(math.isqrt(n))

    a_grid = patch_acts.permute(0, 2, 1).reshape(b, d, grid_h, grid_w)
    g_grid = patch_grads.permute(0, 2, 1).reshape(b, d, grid_h, grid_w)

    weights = torch.mean(g_grid, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * a_grid, dim=1)
    cam = F.relu(cam)

    cam_up = F.interpolate(
        cam.unsqueeze(1),
        size=target_size,
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    cam_np = cam_up.detach().cpu().numpy()
    max_v = float(cam_np.max())
    min_v = float(cam_np.min())
    if max_v > min_v:
        return (cam_np - min_v) / (max_v - min_v)
    return np.zeros_like(cam_np)


def _compute_cnn_cam(
    acts: torch.Tensor,
    grads: torch.Tensor,
    target_size: tuple[int, int],
) -> np.ndarray:
    """Compute Grad-CAM for 2D convolutional feature maps."""
    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * acts, dim=1)
    cam = F.relu(cam)

    cam_up = F.interpolate(
        cam.unsqueeze(1),
        size=target_size,
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    cam_np = cam_up.detach().cpu().numpy()
    max_v = float(cam_np.max())
    min_v = float(cam_np.min())
    if max_v > min_v:
        return (cam_np - min_v) / (max_v - min_v)
    return np.zeros_like(cam_np)


def _blend_heatmap(
    base_gray: np.ndarray,
    cam: np.ndarray,
    alpha: float,
    colormap: int,
) -> np.ndarray:
    """Blend Grad-CAM heatmap with grayscale radiograph into RGB uint8."""
    h, w = base_gray.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    cam_uint8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)

    heatmap_bgr = cv2.applyColorMap(cam_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    base_rgb = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)

    blended = cv2.addWeighted(base_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _extract_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run forward pass and return 2D logits tensor."""
    if hasattr(model, "config") or "AutoModel" in type(model).__name__:
        out = model(pixel_values=x)
    else:
        try:
            out = model(pixel_values=x)
        except TypeError:
            out = model(x)

    logits = out.logits if hasattr(out, "logits") else out
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    return logits


def generate_cam_overlay(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int = 1,
    target_layer: nn.Module | str | None = None,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> CamOverlayResult:
    """Generate Grad-CAM heatmap overlay and anatomical quadrant metadata.

    Parameters
    ----------
    model : nn.Module
        Trained classification model (DINOv2, ConvNeXt, DenseNet121, etc.).
    image_tensor : torch.Tensor
        Input image tensor of shape (C, H, W) or (1, C, H, W).
    target_class : int
        Target class index for gradient computation (default: 1 for TB).
    target_layer : nn.Module or str or None
        Specific layer for feature extraction. If None, auto-detected.
    alpha : float
        Opacity weighting for blending heatmap (0.0 to 1.0, default: 0.5).
    colormap : int
        OpenCV colormap identifier (default: cv2.COLORMAP_JET).

    Returns
    -------
    CamOverlayResult
        NamedTuple with attributes:
        - overlay : np.ndarray of shape (H, W, 3), uint8 RGB visualization.
        - metadata : dict containing peak activation coordinates, anatomical
          quadrant (RUZ, RLZ, LUZ, LLZ), and quadrant energies.
    """
    model.eval()

    x = image_tensor.clone().detach()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)

    device = next(model.parameters()).device
    x = x.to(device).requires_grad_(True)
    target_size = (x.shape[2], x.shape[3])

    layer, arch = resolve_target_layer(model, target_layer)
    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []

    def _forward_hook(
        _m: nn.Module, _inp: Any, out: torch.Tensor | tuple[torch.Tensor, ...]
    ) -> None:
        feat = out if not isinstance(out, tuple) else out[0]
        acts.append(feat)
        feat.register_hook(lambda g: grads.append(g))

    handle = layer.register_forward_hook(_forward_hook)

    try:
        logits = _extract_logits(model, x)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
        pred_class = int(np.argmax(probs))

        score = logits[:, target_class].sum()
        model.zero_grad(set_to_none=True)
        score.backward(retain_graph=True)
    finally:
        handle.remove()

    if not acts or not grads:
        raise RuntimeError("Failed to capture activations or gradients.")

    if arch == "vit":
        cam_map = _compute_vit_cam(acts[0], grads[0], target_size)
    else:
        cam_map = _compute_cnn_cam(acts[0], grads[0], target_size)

    base_gray = _tensor_to_display_image(x)
    overlay = _blend_heatmap(base_gray, cam_map, alpha, colormap)

    metadata = _compute_anatomical_metadata(
        cam=cam_map,
        target_class=target_class,
        prob_tb=float(probs[target_class]),
        predicted_class=pred_class,
    )

    return CamOverlayResult(overlay=overlay, metadata=metadata)
