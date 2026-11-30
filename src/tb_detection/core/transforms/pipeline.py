"""Versioned chest X-ray preprocessing and backbone normalization pipeline."""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

LEGACY_TRAIN_MEAN = 0.61313236
LEGACY_TRAIN_STD = 0.25896055
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

VALID_TRANSFORM_MODES: frozenset[str] = frozenset(
    {
        "otsu_oct15",
        "otsu_nov21",
        "lung_seg_v1",
        "imagenet_rgb",
        "xray_gray_3ch",
        "xrv_standard",
    }
)


def resolve_transform_mode(
    transform_mode: str | None = None,
    *,
    dual_representation: bool = True,
    mask_mode: str | None = None,
    model_name: str | None = None,
) -> str:
    """Resolve effective transform mode from explicit mode or legacy flags."""
    mode = transform_mode or mask_mode
    if mode is not None:
        normalized = mode.strip().lower()
        if normalized == "auto":
            if model_name and "xrv" in model_name.lower():
                return "xrv_standard"
            if model_name and (
                "convnext" in model_name.lower()
                or "resnet" in model_name.lower()
                or "swin" in model_name.lower()
                or "efficientnet" in model_name.lower()
            ):
                return "imagenet_rgb"
            return "otsu_nov21"
        if normalized not in VALID_TRANSFORM_MODES:
            choices = ", ".join(sorted(VALID_TRANSFORM_MODES))
            raise ValueError(
                f"Unknown transform_mode '{mode}'. Expected one of: {choices}"
            )
        return normalized
    return "otsu_nov21" if dual_representation else "xray_gray_3ch"


def get_default_target_size(model_name: str) -> tuple[int, int]:
    """Return backbone-appropriate input resolution ``(height, width)``."""
    lower = model_name.lower()
    if "dinov2" in lower:
        return (518, 518)
    if any(k in lower for k in ("384", "efficientnetv2_s", "convnext_small")):
        return (384, 384)
    if "medsiglip" in lower or "448" in lower:
        return (448, 448)
    return (224, 224)


def get_normalization_stats(
    model_name: str,
    transform_mode: str | None = None,
) -> dict[str, Any]:
    """Return normalization statistics and channel contract for a backbone."""
    mode = resolve_transform_mode(transform_mode, model_name=model_name)
    if mode == "imagenet_rgb":
        return {
            "mode": mode,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "channels": 3,
        }
    if mode == "xrv_standard":
        return {
            "mode": mode,
            "range": (-1024.0, 1024.0),
            "channels": 1,
        }
    return {
        "mode": mode,
        "mean": LEGACY_TRAIN_MEAN,
        "std": LEGACY_TRAIN_STD,
        "channels": 3,
    }


def resize_with_padding(
    image: np.ndarray,
    target_size: tuple[int, int],
) -> np.ndarray:
    """Resize to ``(height, width)`` while preserving aspect ratio."""
    height, width = image.shape[:2]
    target_height, target_width = target_size
    scale = min(target_height / height, target_width / width)
    new_height = max(1, int(height * scale))
    new_width = max(1, int(width * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(image, (new_width, new_height), interpolation=interp)

    pad_height = target_height - new_height
    pad_width = target_width - new_width
    top, bottom = pad_height // 2, pad_height - pad_height // 2
    left, right = pad_width // 2, pad_width - pad_width // 2
    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=0,
    )


def normalize_xray(
    image: np.ndarray,
    train_mean: float | None = None,
    train_std: float | None = None,
    *,
    config: Any = None,
) -> np.ndarray:
    """Scale uint8 pixels with fixed chest X-ray training statistics."""
    default_mean = (
        float(config.train_mean)
        if config is not None and hasattr(config, "train_mean")
        else LEGACY_TRAIN_MEAN
    )
    default_std = (
        float(config.train_std)
        if config is not None and hasattr(config, "train_std")
        else LEGACY_TRAIN_STD
    )
    mean_val = default_mean if train_mean is None else float(train_mean)
    std_val = default_std if train_std is None else float(train_std)
    if std_val <= 0:
        raise ValueError("train_std must be positive")
    scaled = image.astype(np.float32) / 255.0
    return (scaled - mean_val) / std_val


def normalize_xrv(image: np.ndarray) -> np.ndarray:
    """Scale uint8 grayscale image to TorchXRayVision ``[-1024, 1024]``."""
    scaled = image.astype(np.float32) / 255.0
    return (scaled * 2048.0) - 1024.0


def _fallback_roi(
    height: int,
    width: int,
    h_frac: tuple[float, float],
    w_frac: tuple[float, float],
) -> tuple[int, int, int, int]:
    top = max(0, min(height - 1, int(h_frac[0] * height)))
    bottom = max(top + 1, min(height, int(h_frac[1] * height)))
    left = max(0, min(width - 1, int(w_frac[0] * width)))
    right = max(left + 1, min(width, int(w_frac[1] * width)))
    return top, bottom, left, right


def _find_body_bbox(
    image: np.ndarray,
    scale: float,
) -> tuple[int, int, int, int] | None:
    sh, sw = image.shape[:2]
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    k = max(5, int(min(sh, sw) * 0.05))
    k = k if k % 2 == 1 else k + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.15 * float(sh * sw):
        return None
    x, y, w, h = cv2.boundingRect(largest)
    return int(x / scale), int(y / scale), int(w / scale), int(h / scale)


def detect_thorax_roi(
    image: np.ndarray,
    *,
    config: Any = None,
) -> tuple[int, int, int, int]:
    """Detect anatomical thoracic bounding box preserving lung apices."""
    height, width = image.shape[:2]
    h_frac = (
        tuple(config.roi_height_fraction)
        if config is not None and hasattr(config, "roi_height_fraction")
        else (0.02, 0.98)
    )
    w_frac = (
        tuple(config.roi_width_fraction)
        if config is not None and hasattr(config, "roi_width_fraction")
        else (0.02, 0.98)
    )
    fallback = _fallback_roi(height, width, h_frac, w_frac)
    if min(height, width) < 10 or float(np.std(image)) < 1.0:
        return fallback

    max_dim = max(height, width)
    scale = 512.0 / max_dim if max_dim > 512 else 1.0
    sw, sh = max(1, int(width * scale)), max(1, int(height * scale))
    small = (
        cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image
    )
    bbox = _find_body_bbox(small, scale)
    if bbox is None:
        return fallback

    orig_x, orig_y, orig_w, orig_h = bbox
    m_y, m_x = int(0.02 * height), int(0.02 * width)
    top, bottom = max(0, orig_y - m_y), min(height, orig_y + orig_h + m_y)
    left, right = max(0, orig_x - m_x), min(width, orig_x + orig_w + m_x)
    if (bottom - top) < int(0.2 * height) or (right - left) < int(0.2 * width):
        return fallback
    return top, bottom, left, right


def _find_lung_contours(
    thresh: np.ndarray,
    h: int,
    w: int,
) -> list[np.ndarray]:
    k = max(5, int(min(h, w) * 0.03))
    k = k if k % 2 == 1 else k + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_sm)
    contours, _ = cv2.findContours(
        opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    total_area = float(h * w)
    valid = [
        c
        for c in contours
        if 0.02 * total_area < cv2.contourArea(c) < 0.75 * total_area
    ]
    valid.sort(key=cv2.contourArea, reverse=True)
    return list(valid)


def compute_otsu_lung_mask(image: np.ndarray) -> np.ndarray:
    """Compute historical Oct 15 / Nov 21 Otsu contour lung field mask."""
    h, w = image.shape[:2]
    fallback = np.full_like(image, 255)
    if min(h, w) < 20 or float(np.std(image)) < 1.0:
        return fallback

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    by, bx = max(1, int(0.04 * h)), max(1, int(0.04 * w))
    thresh[:by, :] = 0
    thresh[-by:, :] = 0
    thresh[:, :bx] = 0
    thresh[:, -bx:] = 0

    valid = _find_lung_contours(thresh, h, w)
    if not valid:
        return fallback

    mask = np.zeros_like(image)
    cv2.drawContours(mask, valid[:2], -1, 255, thickness=cv2.FILLED)
    d_k = max(3, int(min(h, w) * 0.02))
    d_k = d_k if d_k % 2 == 1 else d_k + 1
    d_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_k, d_k))
    return cv2.dilate(mask, d_kernel)


def generate_lung_mask(
    image: np.ndarray,
    *,
    mask_mode: str = "lung_seg_v1",
) -> np.ndarray:
    """Generate lung field mask according to explicit ``mask_mode``."""
    mode = mask_mode.strip().lower()
    if mode in {"otsu", "otsu_oct15", "otsu_nov21"}:
        return compute_otsu_lung_mask(image)

    h, w = image.shape[:2]
    fallback = np.full_like(image, 255)
    if min(h, w) < 20 or float(np.std(image)) < 1.0:
        return fallback

    try:
        from tb_detection.core.data.lung_segmentation import (
            segment_lung_fields,
        )

        res = segment_lung_fields(
            image,
            preserve_apices=True,
            remove_artifacts=True,
            target_size=(h, w),
        )
        if res.lung_area_fraction > 0.05:
            return res.mask
    except Exception as exc:
        LOGGER.warning(
            "Anatomical lung segmentation failed; falling back to Otsu: %s",
            exc,
        )

    return compute_otsu_lung_mask(image)


def compute_high_pass_residual(image: np.ndarray) -> np.ndarray:
    """Compute high-contrast edge residual highlighting cavitary borders."""
    blurred = cv2.GaussianBlur(image, (9, 9), 2.0)
    diff = cv2.absdiff(image, blurred)
    dst = np.empty_like(diff)
    return cv2.normalize(diff, dst, 0, 255, cv2.NORM_MINMAX)


def _ensure_radiologic_polarity(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    ch, cw = max(1, h // 10), max(1, w // 10)
    corners = (
        image[:ch, :cw],
        image[:ch, -cw:],
        image[-ch:, :cw],
        image[-ch:, -cw:],
    )
    corner_mean = float(np.mean([c.mean() for c in corners]))
    center = image[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    center_mean = float(center.mean()) if center.size > 0 else 0.0
    if corner_mean > 150.0 and corner_mean > (center_mean + 20.0):
        return (255 - image).astype(np.uint8)
    return image


def _normalize_dynamic_range(image: np.ndarray) -> np.ndarray:
    non_zero = image[image > 0]
    if non_zero.size == 0:
        return image
    p_low = float(np.percentile(non_zero, 0.5))
    p_high = float(np.percentile(non_zero, 99.5))
    if p_high <= p_low:
        return image
    clipped = np.clip(image, p_low, p_high)
    stretched = (clipped - p_low) / (p_high - p_low) * 255.0
    return stretched.astype(np.uint8)


def harmonize_xray_radiometry(
    image: np.ndarray,
    *,
    config: Any = None,
) -> np.ndarray:
    """Harmonize digital detector dynamic range and contrast across cohorts."""
    image = _ensure_radiologic_polarity(image)
    image = _normalize_dynamic_range(image)

    h, w = image.shape[:2]
    clip_limit = (
        float(config.clahe_clip_limit)
        if config is not None and hasattr(config, "clahe_clip_limit")
        else 1.5
    )
    tile_grid = (
        tuple(config.clahe_tile_grid_size)
        if config is not None and hasattr(config, "clahe_tile_grid_size")
        else None
    )
    if tile_grid is None:
        th = max(4, int(round(h / 32.0)))
        tw = max(4, int(round(w / 32.0)))
        tile_grid = (th, tw)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(image)


def apply_clahe_uint8(
    image: np.ndarray,
    *,
    clip_limit: float = 1.5,
    tile_grid: tuple[int, int] = (16, 16),
) -> np.ndarray:
    """Apply CLAHE contrast enhancement to a 2D uint8 grayscale image."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(image)


def apply_scanner_augmentation(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    allow_hflip: bool = False,
) -> np.ndarray:
    """Apply deterministic scanner-style and geometric perturbations."""
    img_h, img_w = image.shape[:2]
    angle = float(rng.uniform(-7.0, 7.0))
    scale = float(rng.uniform(0.92, 1.05))
    center = (float(img_w) / 2.0, float(img_h) / 2.0)
    rot = cv2.getRotationMatrix2D(center, angle, scale)
    augmented = cv2.warpAffine(
        image,
        rot,
        (img_w, img_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if allow_hflip and bool(rng.integers(0, 2)):
        augmented = cv2.flip(augmented, 1)

    if float(rng.uniform(0.0, 1.0)) < 0.35:
        down_scale = float(rng.uniform(0.7, 0.92))
        dw = max(16, int(img_w * down_scale))
        dh = max(16, int(img_h * down_scale))
        small = cv2.resize(augmented, (dw, dh), interpolation=cv2.INTER_AREA)
        augmented = cv2.resize(
            small, (img_w, img_h), interpolation=cv2.INTER_LINEAR
        )

    gamma = float(rng.uniform(0.85, 1.18))
    norm = np.clip(augmented.astype(np.float32) / 255.0, 0.0, 1.0)
    augmented_f = np.power(norm, gamma) * 255.0
    contrast = float(rng.uniform(0.85, 1.15))
    brightness = float(rng.uniform(-12.0, 12.0))
    augmented_f = augmented_f * contrast + brightness

    if float(rng.uniform(0.0, 1.0)) < 0.35:
        sigma = float(rng.uniform(1.0, 5.0))
        augmented_f = augmented_f + rng.normal(0.0, sigma, size=image.shape)

    out = np.clip(augmented_f, 0.0, 255.0).astype(np.uint8)
    if float(rng.uniform(0.0, 1.0)) < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def apply_deterministic_augmentation(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    allow_hflip: bool = False,
) -> np.ndarray:
    """Apply reproducible geometric and scanner-style intensity shifts."""
    return apply_scanner_augmentation(image, rng, allow_hflip=allow_hflip)


def apply_augmentation_pipeline(
    image: np.ndarray,
    *,
    augmentation_mode: str = "clahe",
    is_train: bool = False,
    rng: np.random.Generator | None = None,
    use_lung_mask_crop: bool = False,
) -> np.ndarray:
    """Apply switchable CLAHE, optional lung crop, and scanner aug."""
    out = image
    if use_lung_mask_crop:
        mask = compute_otsu_lung_mask(out)
        out = cv2.bitwise_and(out, out, mask=mask)
    if "clahe" in augmentation_mode:
        out = apply_clahe_uint8(out)
    if is_train and "scanner" in augmentation_mode:
        gen = rng if rng is not None else np.random.default_rng(42)
        out = apply_scanner_augmentation(out, gen, allow_hflip=False)
    return out


def apply_transform_mode(
    image: np.ndarray,
    *,
    transform_mode: str = "otsu_nov21",
    normalize: bool = True,
    train_mean: float = LEGACY_TRAIN_MEAN,
    train_std: float = LEGACY_TRAIN_STD,
) -> np.ndarray:
    """Convert 2D uint8 chest X-ray to versioned model-ready float32 tensor.

    Supported ``transform_mode`` values:
    - ``otsu_oct15``: Oct 15 Otsu mask without ``ch1[mask == 0] = 0.0``.
    - ``otsu_nov21``: Nov 21 Otsu mask with ``ch1[mask == 0] = 0.0``.
    - ``lung_seg_v1``: Anatomical mask with ``ch1[mask == 0] = 0``.
    - ``imagenet_rgb``: 3-channel grayscale normalized with ImageNet stats.
    - ``xray_gray_3ch``: 3-channel grayscale with ``normalize_xray``.
    - ``xrv_standard``: 1-channel image scaled to ``[-1024, 1024]``.
    """
    mode = resolve_transform_mode(transform_mode)
    if mode == "xrv_standard":
        ch = (
            normalize_xrv(image)
            if normalize
            else (image.astype(np.float32) / 255.0)
        )
        return ch[None, :, :].astype(np.float32)

    if mode == "imagenet_rgb":
        base = image.astype(np.float32) / 255.0
        rgb = np.stack([base, base, base], axis=0)
        if normalize:
            mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
            std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
            rgb = (rgb - mean) / std
        return rgb.astype(np.float32)

    if mode == "xray_gray_3ch":
        ch = (
            normalize_xray(image, train_mean, train_std)
            if normalize
            else (image.astype(np.float32) / 255.0)
        )
        return np.stack([ch, ch, ch], axis=0).astype(np.float32)

    ch0 = (
        normalize_xray(image, train_mean, train_std)
        if normalize
        else (image.astype(np.float32) / 255.0)
    )
    mask = (
        compute_otsu_lung_mask(image)
        if mode in {"otsu_oct15", "otsu_nov21"}
        else generate_lung_mask(image, mask_mode="lung_seg_v1")
    )
    lung_isolated = cv2.bitwise_and(image, image, mask=mask)
    edge_map = compute_high_pass_residual(image)
    if normalize:
        ch1 = normalize_xray(lung_isolated, train_mean, train_std)
        if mode != "otsu_oct15":
            ch1[mask == 0] = 0.0
        ch2 = normalize_xray(edge_map, train_mean, train_std)
    else:
        ch1 = lung_isolated.astype(np.float32) / 255.0
        ch2 = edge_map.astype(np.float32) / 255.0
    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
