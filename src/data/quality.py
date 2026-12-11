"""Step 6: In-memory image quality check gate (corrupt, size, resolution, blur, brightness)."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


@dataclass
class QualityResult:
    """Result of pre-inference image quality verification."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    reason_keys: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    user_message: str = ""
    user_message_key: str = "qual.passed"
    user_message_params: dict[str, Any] = field(default_factory=dict)
    rgb_array: np.ndarray | None = None


def check_image_bytes(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    max_file_size_mb: float = 15.0,
    min_width: int = 64,
    min_height: int = 64,
    min_laplacian_var: float = 40.0,
    min_brightness: float = 25.0,
    max_brightness: float = 240.0,
    min_pixel_std: float = 8.0,
) -> QualityResult:
    """Validate uploaded image bytes entirely in memory without storing to disk."""
    if not image_bytes:
        return QualityResult(
            passed=False,
            reasons=["empty_file"],
            reason_keys=[{"key": "qual.reason_empty", "params": {}}],
            metrics={"size_bytes": 0, "filename": filename},
            user_message="Retake the photo: uploaded file is empty.",
            user_message_key="qual.fail_empty",
        )

    max_bytes = int(max_file_size_mb * 1024 * 1024)
    if len(image_bytes) > max_bytes:
        mb = f"{len(image_bytes) / (1024 * 1024):.1f}"
        max_mb = f"{max_file_size_mb:.1f}"
        return QualityResult(
            passed=False,
            reasons=["file_too_large"],
            reason_keys=[{"key": "qual.reason_too_large", "params": {"mb": mb, "max_mb": max_mb}}],
            metrics={"size_bytes": len(image_bytes), "max_bytes": max_bytes},
            user_message=(
                f"Retake or compress the photo: file size ({mb} MB) exceeds the {max_mb} MB limit."
            ),
            user_message_key="qual.fail_too_large",
            user_message_params={"mb": mb, "max_mb": max_mb},
        )

    try:
        with Image.open(io.BytesIO(image_bytes), formats=("JPEG", "PNG", "WEBP")) as img:
            width, height = img.size
            if width * height > 16_000_000 or max(width, height) > 8192:
                return QualityResult(
                    passed=False,
                    reasons=["pixel_limit_exceeded"],
                    reason_keys=[{"key": "qual.fail_pixel_limit", "params": {}}],
                    user_message="Resize the photo to at most 16 megapixels and 8,192 pixels per side.",
                    user_message_key="qual.fail_pixel_limit",
                )
            rgb_pil = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.asarray(rgb_pil, dtype=np.uint8)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        return QualityResult(
            passed=False,
            reasons=["invalid_or_corrupt_image"],
            reason_keys=[{"key": "qual.reason_corrupt", "params": {}}],
            metrics={"error": f"{type(exc).__name__}: {exc}", "size_bytes": len(image_bytes)},
            user_message="Retake the photo: invalid or corrupt image file.",
            user_message_key="qual.fail_corrupt",
        )

    return check_rgb_array(
        rgb,
        min_width=min_width,
        min_height=min_height,
        min_laplacian_var=min_laplacian_var,
        min_brightness=min_brightness,
        max_brightness=max_brightness,
        min_pixel_std=min_pixel_std,
    )


def check_rgb_array(
    rgb: np.ndarray,
    min_width: int = 64,
    min_height: int = 64,
    min_laplacian_var: float = 40.0,
    min_brightness: float = 25.0,
    max_brightness: float = 240.0,
    min_pixel_std: float = 8.0,
) -> QualityResult:
    """Evaluate resolution, blur, brightness, and contrast on an RGB uint8 numpy array."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return QualityResult(
            passed=False,
            reasons=["invalid_image_channels"],
            reason_keys=[{"key": "qual.reason_channels", "params": {}}],
            metrics={"shape": tuple(rgb.shape)},
            user_message="Retake the photo: image must be 3-channel RGB.",
            user_message_key="qual.fail_channels",
        )

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Measure blur on standardized 256px width so thresholds do not shift wildly with camera MP
    if width > 0 and height > 0:
        scale = 256.0 / max(width, 1)
        resized_h = max(int(round(height * scale)), 16)
        gray_norm = cv2.resize(gray, (256, resized_h), interpolation=cv2.INTER_AREA)
    else:
        gray_norm = gray

    laplacian_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    pixel_std = float(np.std(gray))

    reasons: list[str] = []
    reason_keys: list[dict[str, Any]] = []
    if width < min_width or height < min_height:
        reasons.append(f"low_resolution ({width}x{height} < {min_width}x{min_height})")
        reason_keys.append({"key": "qual.reason_low_res", "params": {"w": width, "h": height, "mw": min_width, "mh": min_height}})
    if laplacian_var < min_laplacian_var:
        reasons.append(f"blurry_image (sharpness={laplacian_var:.1f} < {min_laplacian_var:.1f})")
        reason_keys.append({"key": "qual.reason_blurry", "params": {"val": f"{laplacian_var:.1f}", "min": f"{min_laplacian_var:.1f}"}})
    if mean_brightness < min_brightness:
        reasons.append(f"too_dark (brightness={mean_brightness:.1f} < {min_brightness:.1f})")
        reason_keys.append({"key": "qual.reason_dark", "params": {"val": f"{mean_brightness:.1f}", "min": f"{min_brightness:.1f}"}})
    if mean_brightness > max_brightness:
        reasons.append(f"overexposed (brightness={mean_brightness:.1f} > {max_brightness:.1f})")
        reason_keys.append({"key": "qual.reason_bright", "params": {"val": f"{mean_brightness:.1f}", "max": f"{max_brightness:.1f}"}})
    if pixel_std < min_pixel_std:
        reasons.append(f"blank_or_low_contrast (std={pixel_std:.1f} < {min_pixel_std:.1f})")
        reason_keys.append({"key": "qual.reason_low_std", "params": {"val": f"{pixel_std:.1f}", "min": f"{min_pixel_std:.1f}"}})

    metrics = {
        "width": width,
        "height": height,
        "laplacian_var": round(laplacian_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "pixel_std": round(pixel_std, 2),
    }

    if reasons:
        return QualityResult(
            passed=False,
            reasons=reasons,
            reason_keys=reason_keys,
            metrics=metrics,
            user_message="Retake the photo: " + "; ".join(reasons) + ".",
            user_message_key="qual.fail_generic",
            rgb_array=None,
        )

    return QualityResult(
        passed=True,
        reasons=[],
        reason_keys=[],
        metrics=metrics,
        user_message="Image quality check passed.",
        user_message_key="qual.passed",
        rgb_array=rgb,
    )
