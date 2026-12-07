"""Unit tests for Step 6 image quality gate."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.data.quality import check_image_bytes


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_quality_rejects_corrupt_oversized_dark_blurry_and_low_res() -> None:
    assert not check_image_bytes(b"").passed
    assert not check_image_bytes(b"not-an-image").passed
    assert "invalid_or_corrupt_image" in check_image_bytes(b"not-an-image").reasons

    # Oversized rejection without needing giant allocation
    res_big = check_image_bytes(b"x" * 2048, max_file_size_mb=0.001)
    assert not res_big.passed
    assert "file_too_large" in res_big.reasons

    # Low resolution
    tiny = _encode_png(np.full((32, 32, 3), 120, dtype=np.uint8))
    assert not check_image_bytes(tiny).passed

    # Too dark
    dark = _encode_png(np.full((128, 128, 3), 5, dtype=np.uint8))
    assert not check_image_bytes(dark).passed

    # Blurry (smooth low-frequency gradient with near-zero Laplacian variance)
    x = np.linspace(60, 140, 160, dtype=np.uint8)
    smooth = np.tile(x, (160, 1))
    blurry = np.stack([smooth, smooth, smooth], axis=2)
    res_blur = check_image_bytes(_encode_png(blurry), min_laplacian_var=40.0)
    assert not res_blur.passed
    assert any("blurry_image" in r for r in res_blur.reasons)


def test_quality_accepts_sharp_preset_and_rejects_blurred_preset() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sharp_path = repo_root / "app" / "assets" / "demo_presets" / "01_clear_diseased_tomato_early_blight.jpg"
    blur_path = repo_root / "app" / "assets" / "demo_presets" / "03_blurry_tomato_leaf.jpg"

    sharp_res = check_image_bytes(sharp_path.read_bytes())
    blur_res = check_image_bytes(blur_path.read_bytes())
    assert sharp_res.passed is True
    assert blur_res.passed is False
    assert any("blurry_image" in r for r in blur_res.reasons)
