"""Step 7: Rough, unvalidated OpenCV HSV leaf and lesion affected-area overlay."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

AFFECTED_AREA_DISCLAIMER = (
    "Affected-area estimate is a rough HSV color heuristic and is NOT validated "
    "as an agronomic disease severity score. Grad-CAM is not a spray area."
)


@dataclass
class AffectedAreaResult:
    """Output of HSV leaf & lesion segmentation."""

    affected_area_pct: float
    leaf_coverage_pct: float
    leaf_pixels: int
    lesion_pixels: int
    overlay_rgb: np.ndarray
    leaf_mask: np.ndarray
    lesion_mask: np.ndarray
    disclaimer_key: str = "sev.disclaimer"
    disclaimer: str = AFFECTED_AREA_DISCLAIMER


def estimate_affected_leaf_area(rgb: np.ndarray, suppress_nonleaf_bg: bool = False) -> AffectedAreaResult:
    """Segment leaf tissue vs discolored lesion regions in HSV space (rough heuristic).

    Anchors foliage around green Excess-Green / hue bands (filling interior leaf holes)
    so bare brown field soil outside a seedling is not miscounted as leaf lesion area.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image array with shape (H, W, 3).")

    work_rgb = rgb
    fg_suppression_mask: np.ndarray | None = None
    if suppress_nonleaf_bg:
        from src.severity.field_preprocess import isolate_leaf_foreground

        work_rgb, fg_suppression_mask, info = isolate_leaf_foreground(rgb, crop_to_leaf=False)
        if not info.get("applied", False):
            fg_suppression_mask = None

    hsv = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    rf = work_rgb[:, :, 0].astype(np.float32)
    gf = work_rgb[:, :, 1].astype(np.float32)
    bf = work_rgb[:, :, 2].astype(np.float32)
    exg = 2.0 * gf - rf - bf
    total_pixels = int(work_rgb.shape[0] * work_rgb.shape[1])

    # Anchor foliage to chlorophyll-dominant regions (require G>R or strong ExG alongside foliar hue)
    # so khaki/clay Indian soil (where 2G-R-B > 8 with R>=G) never seeds the leaf mask.
    g_minus_r = gf - rf
    green_anchor = (
        (h >= 27) & (h <= 94) & (s >= 32) & (v >= 30) & ((g_minus_r > 0.0) | (exg > 18.0))
    ) & (v <= 248)
    anchor_u8 = green_anchor.astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    anchor_u8 = cv2.morphologyEx(anchor_u8, cv2.MORPH_OPEN, k_open)
    n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(anchor_u8)
    if n_cc > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = areas >= max(12, 0.004 * total_pixels)
        if np.any(keep):
            filtered = np.zeros_like(anchor_u8)
            for idx, is_kept in enumerate(keep, start=1):
                if is_kept:
                    filtered[cc_lab == idx] = 255
            anchor_u8 = filtered
    anchor_u8 = cv2.dilate(anchor_u8, k_halo, iterations=1)
    anchor_u8 = cv2.morphologyEx(anchor_u8, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(anchor_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    foliage_envelope = np.zeros_like(anchor_u8)
    if contours:
        cv2.drawContours(foliage_envelope, contours, -1, 255, thickness=cv2.FILLED)

    if int(np.count_nonzero(foliage_envelope)) >= 32:
        leaf_mask = cv2.bitwise_and(
            foliage_envelope,
            ((s >= 28) & (v >= 25) & (v <= 248) & (h >= 8) & (h <= 98)).astype(np.uint8) * 255,
        )
    else:
        leaf_mask = ((s >= 28) & (v >= 25) & (v <= 248) & (h >= 8) & (h <= 98)).astype(np.uint8) * 255
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, k_close)

    if fg_suppression_mask is not None:
        leaf_mask = cv2.bitwise_and(leaf_mask, fg_suppression_mask)

    # Healthy chlorophyll band: vivid green hue [34..88], sunlit young lime-green (G-R>=8, ExG>=18, hue>=25),
    # or sunlit leaf specular wash (low saturation + high brightness) without masking real yellow blight.
    healthy_green = (
        ((h >= 34) & (h <= 88) & (s >= 35) & (v >= 35))
        | ((s < 85) & (v > 110) & (exg > 0))
        | ((g_minus_r >= 8.0) & (exg >= 18.0) & (h >= 25) & (s >= 32))
    )

    # Discolored lesion band inside leaf mask: saturated chlorosis (yellow-brown 8..33, S>=80),
    # or dark saturated necrosis
    chlorotic_or_brown = (h >= 8) & (h < 34) & (s >= 80) & (v >= 25)
    dark_necrotic = (leaf_mask > 0) & (~healthy_green) & (v < 85) & (s >= 70)
    lesion_raw = ((leaf_mask > 0) & (chlorotic_or_brown | dark_necrotic) & (~healthy_green)).astype(np.uint8) * 255
    lesion_mask = cv2.morphologyEx(lesion_raw, cv2.MORPH_OPEN, k_open)

    leaf_pixels = int(np.count_nonzero(leaf_mask))
    lesion_pixels = int(np.count_nonzero(lesion_mask))

    affected_pct = (100.0 * lesion_pixels / leaf_pixels) if leaf_pixels > 0 else 0.0
    leaf_cov_pct = 100.0 * leaf_pixels / max(total_pixels, 1)

    overlay = work_rgb.copy()
    if lesion_pixels > 0:
        red_tint = overlay.copy()
        red_tint[lesion_mask > 0] = [220, 45, 45]
        overlay = cv2.addWeighted(red_tint, 0.45, overlay, 0.55, 0.0)

    leaf_contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if leaf_contours:
        cv2.drawContours(overlay, leaf_contours, -1, (40, 200, 90), 2)

    return AffectedAreaResult(
        affected_area_pct=round(float(affected_pct), 2),
        leaf_coverage_pct=round(float(leaf_cov_pct), 2),
        leaf_pixels=leaf_pixels,
        lesion_pixels=lesion_pixels,
        overlay_rgb=overlay,
        leaf_mask=leaf_mask,
        lesion_mask=lesion_mask,
    )
