"""Wild-field leaf foreground isolation (ExG + HSV + GrabCut) and TTA preprocessing."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def isolate_leaf_foreground(
    rgb: np.ndarray,
    bg_fill: tuple[int, int, int] = (118, 120, 122),
    crop_to_leaf: bool = True,
    grabcut_iters: int = 2,
    grabcut_max_dim: int = 224,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Isolate foreground foliage from cluttered outdoor backgrounds (soil/sky/hands).

    Runs GrabCut on a fast downscaled proxy (<=224px) and upsamples the foreground mask cleanly
    back to native image resolution, keeping CPU latency fast even on large phone photos.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB uint8 image with shape (H, W, 3).")

    h_img, w_img = rgb.shape[:2]
    max_side = max(h_img, w_img)
    if max_side > grabcut_max_dim:
        scale = grabcut_max_dim / float(max_side)
        sw = max(32, int(round(w_img * scale)))
        sh = max(32, int(round(h_img * scale)))
        work_rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        work_rgb = rgb

    sh, sw = work_rgb.shape[:2]
    rf = work_rgb[:, :, 0].astype(np.float32)
    gf = work_rgb[:, :, 1].astype(np.float32)
    bf = work_rgb[:, :, 2].astype(np.float32)

    hsv = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Excess Green index + chrominance mask (separates green/chlorotic foliage from red/brown soil)
    exg = 2.0 * gf - rf - bf
    exg_pos = exg > 8.0
    foliage_chroma = (hue >= 24) & (hue <= 95) & (sat >= 35) & (val >= 30) & (val <= 245) & (exg > -6.0)

    seed_fg = exg_pos | foliage_chroma
    fg_frac = float(np.mean(seed_fg))

    if fg_frac < 0.03 or fg_frac > 0.94:
        mask_full = np.ones((h_img, w_img), dtype=np.uint8) * 255
        return rgb.copy(), mask_full, {"applied": False, "reason": f"fg_frac={fg_frac:.3f}"}

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    margin_y = max(3, sh // 16)
    margin_x = max(3, sw // 16)
    gc_mask[:margin_y, :] = cv2.GC_BGD
    gc_mask[-margin_y:, :] = cv2.GC_BGD
    gc_mask[:, :margin_x] = cv2.GC_BGD
    gc_mask[:, -margin_x:] = cv2.GC_BGD

    gc_mask[seed_fg] = cv2.GC_PR_FGD
    gc_mask[exg > 32.0] = cv2.GC_FGD

    if np.any(gc_mask == cv2.GC_BGD) and (
        np.any(gc_mask == cv2.GC_FGD) or np.any(gc_mask == cv2.GC_PR_FGD)
    ):
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(
                work_rgb,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                grabcut_iters,
                cv2.GC_INIT_WITH_MASK,
            )
            final_fg = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        except Exception:
            final_fg = seed_fg
    else:
        final_fg = seed_fg

    mask_small = (final_fg.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_CLOSE, kernel)
    mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_OPEN, kernel)

    if float(np.mean(mask_small > 0)) < 0.04:
        mask_small = (seed_fg.astype(np.uint8) * 255)
    if float(np.mean(mask_small > 0)) < 0.04:
        return rgb.copy(), np.ones((h_img, w_img), dtype=np.uint8) * 255, {"applied": False, "reason": "low_mask"}

    if (sh, sw) != (h_img, w_img):
        mask_u8 = cv2.resize(mask_small, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
    else:
        mask_u8 = mask_small

    kept_frac = float(np.mean(mask_u8 > 0))
    isolated = np.empty_like(rgb)
    isolated[:, :] = bg_fill
    fg_bool = mask_u8 > 0
    isolated[fg_bool] = rgb[fg_bool]

    if crop_to_leaf:
        ys, xs = np.where(fg_bool)
        if len(ys) > 0:
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            pad_y = max(4, int(0.08 * (y1 - y0 + 1)))
            pad_x = max(4, int(0.08 * (x1 - x0 + 1)))
            y0 = max(0, y0 - pad_y)
            y1 = min(h_img, y1 + pad_y + 1)
            x0 = max(0, x0 - pad_x)
            x1 = min(w_img, x1 + pad_x + 1)
            isolated = isolated[y0:y1, x0:x1]
            mask_u8 = mask_u8[y0:y1, x0:x1]

    return isolated, mask_u8, {
        "applied": True,
        "kept_fg_pct": round(kept_frac * 100.0, 2),
        "output_shape": [int(isolated.shape[0]), int(isolated.shape[1])],
    }


def build_tta_views(rgb: np.ndarray) -> list[np.ndarray]:
    """Generate 4 lightweight Test-Time Augmentation views for field classification robustness."""
    h, w = rgb.shape[:2]
    views = [rgb, np.ascontiguousarray(rgb[:, ::-1, :])]
    cy0, cy1 = int(h * 0.06), int(h * 0.94)
    cx0, cx1 = int(w * 0.06), int(w * 0.94)
    if cy1 - cy0 >= 32 and cx1 - cx0 >= 32:
        cropped = rgb[cy0:cy1, cx0:cx1]
        views.append(cropped)
        views.append(np.ascontiguousarray(cropped[:, ::-1, :]))
    return views
