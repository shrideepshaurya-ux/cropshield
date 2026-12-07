"""Step 7: Rough, unvalidated OpenCV HSV leaf and lesion affected-area overlay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    disclaimer: str = AFFECTED_AREA_DISCLAIMER


def estimate_affected_leaf_area(rgb: np.ndarray) -> AffectedAreaResult:
    """Segment leaf tissue vs discolored lesion regions in HSV space (rough heuristic)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image array with shape (H, W, 3).")

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total_pixels = int(rgb.shape[0] * rgb.shape[1])

    # Estimate leaf foreground via chromatic saturation + plant hue band (excludes gray/white/black bg)
    # Hue in OpenCV is [0, 179]: ~10..95 covers brown/orange/yellow/green foliage tones
    leaf_mask = ((s >= 28) & (v >= 25) & (v <= 248) & (h >= 8) & (h <= 98)).astype(np.uint8) * 255

    # Also detect bright background border uniformity fallback when saturation mask is empty
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel)

    # Healthy foliage band: vivid green hue [34..88] with moderate saturation
    healthy_green = (h >= 34) & (h <= 88) & (s >= 35) & (v >= 35)

    # Discolored lesion band inside leaf mask: chlorosis (yellow ~18..33),
    # necrotic brown/orange spots (~8..22), or dark blight patches inside leaf boundary
    chlorotic_or_brown = (h >= 8) & (h < 34) & (s >= 30) & (v >= 25)
    dark_necrotic = (leaf_mask > 0) & (~healthy_green) & (v < 95)
    lesion_raw = ((leaf_mask > 0) & (chlorotic_or_brown | dark_necrotic) & (~healthy_green)).astype(np.uint8) * 255
    lesion_mask = cv2.morphologyEx(lesion_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    leaf_pixels = int(np.count_nonzero(leaf_mask))
    lesion_pixels = int(np.count_nonzero(lesion_mask))

    affected_pct = (100.0 * lesion_pixels / leaf_pixels) if leaf_pixels > 0 else 0.0
    leaf_cov_pct = (100.0 * leaf_pixels / max(total_pixels, 1))

    # Build semi-transparent visual overlay: green contour for leaf, red highlight for affected spots
    overlay = rgb.copy()
    if lesion_pixels > 0:
        red_tint = overlay.copy()
        red_tint[lesion_mask > 0] = [220, 45, 45]
        overlay = cv2.addWeighted(red_tint, 0.45, overlay, 0.55, 0.0)

    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay, contours, -1, (40, 200, 90), 2)

    return AffectedAreaResult(
        affected_area_pct=round(float(affected_pct), 2),
        leaf_coverage_pct=round(float(leaf_cov_pct), 2),
        leaf_pixels=leaf_pixels,
        lesion_pixels=lesion_pixels,
        overlay_rgb=overlay,
        leaf_mask=leaf_mask,
        lesion_mask=lesion_mask,
    )
