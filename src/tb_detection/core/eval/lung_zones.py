"""Anatomical lung-mask 6-zone segmentation and attribution analysis (A5/A6).

Replaces naive image quadrants with patient-relative lung zones derived from
anatomical lung masks: RU, RM, RL, LU, LM, LL plus explicit Outside Lung
Fields (neck, mediastinum outside masks, subdiaphragmatic abdomen, borders,
and radiopaque L/R markers).
"""

from __future__ import annotations

import cv2
import numpy as np

from tb_detection.core.data.lung_segmentation import segment_lung_fields
from tb_detection.core.transforms.pipeline import compute_otsu_lung_mask
from tb_detection.core.eval.case_result import (
    ALL_ATTRIBUTION_REGIONS,
    LUNG_ZONE_CODES,
    ZONE_FULL_NAMES,
    LungZoneBreakdown,
)

OUTSIDE_LUNG_FRACTION_THRESHOLD = 0.50


def detect_border_and_marker_mask(
    gray: np.ndarray,
    *,
    border_fraction: float = 0.04,
) -> np.ndarray:
    """Identify peripheral frame borders and isolated L/R marker pixels."""
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    by = max(1, int(round(h * border_fraction)))
    bx = max(1, int(round(w * border_fraction)))
    mask[:by, :] = 255
    mask[h - by :, :] = 255
    mask[:, :bx] = 255
    mask[:, w - bx :] = 255

    # Small high-intensity isolated components near upper corners (L/R stamps).
    bright = ((gray >= 210) & (mask == 0)).astype(np.uint8) * 255
    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bright, connectivity=8
    )
    max_marker_area = max(16, int(0.012 * h * w))
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])
        in_upper_corner = cy < 0.30 * h and (cx < 0.25 * w or cx > 0.75 * w)
        if area <= max_marker_area and in_upper_corner:
            mask[labels == lbl] = 255
    return mask


def _split_thirds_for_lung(
    side_mask: np.ndarray,
    prefix: str,
) -> dict[str, np.ndarray]:
    ys, _xs = np.where(side_mask > 0)
    zones = {
        f"{prefix}U": np.zeros_like(side_mask, dtype=bool),
        f"{prefix}M": np.zeros_like(side_mask, dtype=bool),
        f"{prefix}L": np.zeros_like(side_mask, dtype=bool),
    }
    if len(ys) == 0:
        return zones
    y_min = int(ys.min())
    y_max = int(ys.max())
    span = max(1, y_max - y_min + 1)
    y1 = y_min + span / 3.0
    y2 = y_min + (2.0 * span) / 3.0
    h, _w = side_mask.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None]
    active = side_mask > 0
    zones[f"{prefix}U"] = active & (yy < y1)
    zones[f"{prefix}M"] = active & (yy >= y1) & (yy < y2)
    zones[f"{prefix}L"] = active & (yy >= y2)
    return zones


def _interior_thoracic_lung_mask(img: np.ndarray) -> np.ndarray:
    """Segment bilateral lung fields via interior-thorax Otsu threshold.

    Excludes dark peripheral background corners when computing the threshold so
    lower-lobe and hilar parenchyma are not dropped on bright radiographs.
    """
    h, w = img.shape[:2]
    if min(h, w) < 20 or float(np.std(img)) < 1.0:
        return np.zeros_like(img)
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    by, bx = max(1, int(0.08 * h)), max(1, int(0.12 * w))
    roi = blurred[by : int(0.88 * h), bx : w - bx]
    fg = roi[(roi >= 25) & (roi <= 235)]
    if fg.size > 100:
        otsu_t, _ = cv2.threshold(
            fg.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        thresh: np.ndarray = (
            (blurred < otsu_t) & (blurred >= 18)
        ).astype(np.uint8) * 255
    else:
        _, raw_otsu = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        thresh = np.asarray(raw_otsu, dtype=np.uint8)
    my, mx = max(1, int(0.06 * h)), max(1, int(0.06 * w))
    thresh[:my, :] = 0
    thresh[-my:, :] = 0
    thresh[:, :mx] = 0
    thresh[:, -mx:] = 0

    k = max(5, int(min(h, w) * 0.03) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    cnts, _ = cv2.findContours(
        opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    tot = float(h * w)
    valid = sorted(
        [c for c in cnts if 0.02 * tot < cv2.contourArea(c) < 0.75 * tot],
        key=cv2.contourArea,
        reverse=True,
    )
    if not valid:
        return np.zeros_like(img)
    mask = np.zeros_like(img)
    cv2.drawContours(mask, valid[:2], -1, 255, thickness=cv2.FILLED)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)


def build_lung_zone_masks(
    gray: np.ndarray,
    *,
    target_size: tuple[int, int] | None = None,
    pa_orientation: bool = True,
    precomputed_lung_mask: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, float, float]:
    """Build masks for RU/RM/RL/LU/LM/LL and Outside Lung Fields.

    Under PA convention (``pa_orientation=True``), image-left (smaller x)
    maps to Patient Right and image-right (larger x) maps to Patient Left.
    """
    if target_size is not None and gray.shape[:2] != target_size:
        img = cv2.resize(
            gray,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_AREA,
        )
    else:
        img = gray
    h, w = img.shape[:2]

    border_mask = detect_border_and_marker_mask(img)
    if precomputed_lung_mask is not None:
        raw_lung: np.ndarray = (precomputed_lung_mask > 0).astype(
            np.uint8
        ) * 255
        if raw_lung.shape[:2] != (h, w):
            raw_lung = np.asarray(
                cv2.resize(raw_lung, (w, h), interpolation=cv2.INTER_NEAREST),
                dtype=np.uint8,
            )
        seg_conf = 1.0 if np.any(raw_lung > 0) else 0.0
    else:
        seg = segment_lung_fields(
            img, preserve_apices=True, remove_artifacts=True
        )
        seg_frac = float(np.count_nonzero(seg.mask)) / float(max(1, h * w))
        if 0.15 <= seg_frac <= 0.55:
            raw_lung = seg.mask
            seg_conf = float(seg.confidence_score)
        else:
            thor = _interior_thoracic_lung_mask(img)
            thor_frac = float(np.count_nonzero(thor)) / float(max(1, h * w))
            if 0.05 <= thor_frac <= 0.85:
                raw_lung = thor
                seg_conf = 0.75
            else:
                otsu = compute_otsu_lung_mask(img)
                otsu_frac = float(np.count_nonzero(otsu)) / float(
                    max(1, h * w)
                )
                if 0.05 <= otsu_frac <= 0.85:
                    raw_lung = otsu
                    seg_conf = 0.55
                else:
                    raw_lung = np.zeros((h, w), dtype=np.uint8)
                    seg_conf = 0.15

    clean_lung = ((raw_lung > 0) & (border_mask == 0)).astype(np.uint8) * 255
    lung_area_frac = float(np.count_nonzero(clean_lung)) / float(max(1, h * w))

    mid_x = w / 2.0
    xx = np.arange(w, dtype=np.float32)[None, :]
    img_left_mask = ((clean_lung > 0) & (xx < mid_x)).astype(np.uint8) * 255
    img_right_mask = ((clean_lung > 0) & (xx >= mid_x)).astype(np.uint8) * 255

    if pa_orientation:
        patient_right_mask = img_left_mask
        patient_left_mask = img_right_mask
    else:
        patient_right_mask = img_right_mask
        patient_left_mask = img_left_mask

    zone_masks: dict[str, np.ndarray] = {}
    zone_masks.update(_split_thirds_for_lung(patient_right_mask, "R"))
    zone_masks.update(_split_thirds_for_lung(patient_left_mask, "L"))
    inside_any = np.zeros((h, w), dtype=bool)
    for k in LUNG_ZONE_CODES:
        inside_any |= zone_masks[k]
    zone_masks["Outside"] = ~inside_any
    return zone_masks, clean_lung, border_mask, lung_area_frac, seg_conf


def analyze_cam_in_lung_zones(
    cam_heatmap: np.ndarray,
    gray: np.ndarray,
    *,
    target_size: tuple[int, int] | None = None,
    pa_orientation: bool = True,
    precomputed_lung_mask: np.ndarray | None = None,
) -> tuple[LungZoneBreakdown, np.ndarray, np.ndarray]:
    """Compute unified peak zone, mean zone energies, and inside-lung stats."""
    zone_masks, lung_mask, border_mask, area_frac, seg_conf = (
        build_lung_zone_masks(
            gray,
            target_size=target_size,
            pa_orientation=pa_orientation,
            precomputed_lung_mask=precomputed_lung_mask,
        )
    )
    h, w = lung_mask.shape[:2]
    cam: np.ndarray = np.asarray(cam_heatmap, dtype=np.float32)
    if cam.shape[:2] != (h, w):
        cam = np.asarray(
            cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    cam = np.asarray(np.clip(cam, 0.0, None), dtype=np.float32)
    if float(cam.max()) > 0:
        cam = cam / float(cam.max())

    total_mass = float(cam.sum())
    inside_mask = lung_mask > 0
    if total_mass > 1e-8:
        inside_frac = float(cam[inside_mask].sum()) / total_mass
        outside_frac = float(cam[~inside_mask].sum()) / total_mass
        border_frac = float(cam[border_mask > 0].sum()) / total_mass
    else:
        inside_frac = 0.0
        outside_frac = 1.0
        border_frac = 0.0

    flat_idx = int(np.argmax(cam))
    peak_y, peak_x = divmod(flat_idx, w)
    peak_region = "Outside"
    for z_code in ALL_ATTRIBUTION_REGIONS:
        if zone_masks[z_code][peak_y, peak_x]:
            peak_region = z_code
            break

    mean_energies: dict[str, float] = {}
    for z_code in ALL_ATTRIBUTION_REGIONS:
        zm = zone_masks[z_code]
        mean_energies[z_code] = (
            round(float(cam[zm].mean()), 4) if np.any(zm) else 0.0
        )

    non_empty_lung = [z for z in LUNG_ZONE_CODES if np.any(zone_masks[z])]
    if non_empty_lung:
        highest_mean = max(
            non_empty_lung,
            key=lambda k: (mean_energies[k], -LUNG_ZONE_CODES.index(k)),
        )
    else:
        highest_mean = "Outside"

    peak_agrees = peak_region == highest_mean
    outside_warning = (
        inside_frac < OUTSIDE_LUNG_FRACTION_THRESHOLD
        or peak_region == "Outside"
    )
    breakdown = LungZoneBreakdown(
        peak_coords=(int(peak_x), int(peak_y)),
        peak_grid_size=(int(w), int(h)),
        peak_region=peak_region,
        peak_region_name=ZONE_FULL_NAMES[peak_region],
        highest_mean_lung_zone=highest_mean,
        highest_mean_lung_zone_name=ZONE_FULL_NAMES[highest_mean],
        peak_vs_mean_agree=peak_agrees,
        mean_region_energies=mean_energies,
        inside_lung_fraction=round(inside_frac, 4),
        outside_lung_fraction=round(outside_frac, 4),
        border_marker_fraction=round(border_frac, 4),
        outside_lung_warning=outside_warning,
        lung_area_fraction=round(area_frac, 4),
        segmentation_confidence=round(seg_conf, 3),
    )

    zone_id_map = np.zeros((h, w), dtype=np.uint8)
    for idx, z_code in enumerate(LUNG_ZONE_CODES, start=1):
        zone_id_map[zone_masks[z_code]] = idx
    return breakdown, lung_mask, zone_id_map
