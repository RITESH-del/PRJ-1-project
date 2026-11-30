"""Multi-scale and multi-crop Test-Time Augmentation (TTA) pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TTAConfig:
    """Configuration for Test-Time Augmentation (TTA) inference."""

    scales: tuple[int, ...] = (480, 518, 560)
    hflip: bool = True
    multi_crop: bool = False
    crop_scale: float = 1.08
    crop_mode: str = "center"
    aggregation: str = "mean"

    @property
    def num_views(self) -> int:
        """Total number of augmented views generated per sample."""
        flips = 2 if self.hflip else 1
        if not self.multi_crop:
            return len(self.scales) * flips
        if self.crop_mode == "five_crop":
            return len(self.scales) * 6 * flips
        return len(self.scales) * 2 * flips


def _forward_logits(model: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
    """Forward pass extracting raw logits from arbitrary model wrappers."""
    try:
        out = model(pixel_values=tensor)
    except TypeError:
        out = model(tensor)
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        return out[0]
    return getattr(out, "logits", out)


def _extract_crops(
    x_up: torch.Tensor,
    scale: int,
    crop_mode: str,
) -> list[tuple[torch.Tensor, str]]:
    """Extract spatial crops of size (scale, scale) from upscaled tensor."""
    diff = x_up.shape[-1] - scale
    top_c = diff // 2
    left_c = diff // 2
    b_c = top_c + scale
    r_c = left_c + scale
    diff_end = diff + scale
    center_crop = x_up[:, :, top_c:b_c, left_c:r_c]
    crops = [(center_crop, f"scale_{scale}_crop_center")]

    if crop_mode == "five_crop":
        tl = x_up[:, :, 0:scale, 0:scale]
        tr = x_up[:, :, 0:scale, diff:diff_end]
        bl = x_up[:, :, diff:diff_end, 0:scale]
        br = x_up[:, :, diff:diff_end, diff:diff_end]
        crops.extend(
            [
                (tl, f"scale_{scale}_crop_top_left"),
                (tr, f"scale_{scale}_crop_top_right"),
                (bl, f"scale_{scale}_crop_bottom_left"),
                (br, f"scale_{scale}_crop_bottom_right"),
            ]
        )
    return crops


def _generate_scale_views(
    images: torch.Tensor,
    scale: int,
    config: TTAConfig,
) -> list[tuple[torch.Tensor, str]]:
    """Generate canonical, flipped, and optional crop views for one scale."""
    if images.shape[-2:] == (scale, scale):
        x_s = images
    else:
        x_s = F.interpolate(
            images,
            size=(scale, scale),
            mode="bilinear",
            align_corners=False,
        )

    views: list[tuple[torch.Tensor, str]] = [(x_s, f"scale_{scale}_canonical")]
    if config.hflip:
        views.append(
            (torch.flip(x_s, dims=[-1]), f"scale_{scale}_hflip")
        )

    if config.multi_crop:
        s_up = max(scale + 2, int(round(scale * config.crop_scale)))
        x_up = F.interpolate(
            images,
            size=(s_up, s_up),
            mode="bilinear",
            align_corners=False,
        )
        crop_list = _extract_crops(x_up, scale, config.crop_mode)
        for crop_tensor, tag in crop_list:
            views.append((crop_tensor, tag))
            if config.hflip:
                views.append(
                    (torch.flip(crop_tensor, dims=[-1]), f"{tag}_hflip")
                )
    return views


def generate_tta_views(
    images: torch.Tensor,
    config: TTAConfig | None = None,
) -> list[tuple[torch.Tensor, str]]:
    """Generate multi-scale and multi-crop augmented views for input batch.

    Args:
        images: Input tensor of shape (B, C, H, W) or (C, H, W).
        config: Optional TTAConfig configuration.

    Returns:
        List of (augmented_tensor, view_tag) tuples.
    """
    cfg = config or TTAConfig()
    input_tensor = images.unsqueeze(0) if images.ndim == 3 else images

    all_views: list[tuple[torch.Tensor, str]] = []
    for scale in cfg.scales:
        scale_views = _generate_scale_views(input_tensor, scale, cfg)
        all_views.extend(scale_views)

    return all_views


def _aggregate_probabilities(
    view_probs: list[torch.Tensor],
    aggregation: str = "mean",
) -> torch.Tensor:
    """Aggregate probability tensors across augmented views."""
    stacked = torch.stack(view_probs, dim=0)
    if aggregation == "geom_mean":
        log_probs = torch.log(torch.clamp(stacked, min=1e-7))
        mean_log = torch.mean(log_probs, dim=0)
        geom = torch.exp(mean_log)
        return geom / torch.sum(geom, dim=-1, keepdim=True)

    return torch.mean(stacked, dim=0)


def predict_batch_with_tta(
    model: nn.Module,
    images: torch.Tensor,
    config: TTAConfig | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Perform multi-view TTA inference over an image batch.

    Evaluates predictions across multiple spatial scales and orientations,
    averaging softmax probabilities to eliminate edge and scaling artifacts.

    Args:
        model: Trained PyTorch classification model.
        images: Tensor of shape (B, C, H, W) or (C, H, W).
        config: TTAConfig specifying scales, flips, and crops.
        device: Target compute device.

    Returns:
        Tuple of (averaged_probabilities, metadata_dict).
    """
    cfg = config or TTAConfig()
    x = images.unsqueeze(0) if images.ndim == 3 else images
    if device is not None:
        x = x.to(device)

    views = generate_tta_views(x, cfg)
    view_probs: list[torch.Tensor] = []
    view_records: list[dict[str, Any]] = []

    model.eval()
    with torch.no_grad():
        for view_tensor, tag in views:
            if device is not None:
                view_tensor = view_tensor.to(device)
            logits = _forward_logits(model, view_tensor)
            probs = torch.softmax(logits, dim=-1)
            view_probs.append(probs)

            tb_prob_sample = float(probs[0, 1].cpu().item())
            norm_prob_sample = float(probs[0, 0].cpu().item())
            view_records.append(
                {
                    "view": tag,
                    "prob_tb": round(tb_prob_sample, 4),
                    "prob_normal": round(norm_prob_sample, 4),
                }
            )

    avg_probs = _aggregate_probabilities(view_probs, cfg.aggregation)

    stacked_tb = torch.stack([p[:, 1] for p in view_probs], dim=0)
    uncertainty_std = float(torch.std(stacked_tb, dim=0).mean().cpu().item())

    metadata: dict[str, Any] = {
        "enabled": True,
        "num_views": len(views),
        "scales": list(cfg.scales),
        "hflip": cfg.hflip,
        "multi_crop": cfg.multi_crop,
        "uncertainty_std": round(uncertainty_std, 4),
        "view_details": view_records,
    }

    return avg_probs, metadata
