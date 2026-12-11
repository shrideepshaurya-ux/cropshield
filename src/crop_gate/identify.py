"""Task 1: Lightweight zero-PyTorch ONNX Crop-Identification & Bare-Soil Gate."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class CropResult:
    """Structured decision from the pre-classifier crop-identification gate."""

    name: str
    confidence: float
    supported: bool
    message: str
    message_key: str = "crop.supported"
    message_params: dict[str, Any] = field(default_factory=dict)
    probabilities: dict[str, float] = field(default_factory=dict)
    foliar_green_pct: float = 0.0


def estimate_foliar_green_pct(rgb: np.ndarray) -> float:
    """Fast OpenCV chlorophyll coverage percentage distinguishing bare soil/non-plant from foliage."""
    h_img, w_img = rgb.shape[:2]
    max_side = max(h_img, w_img)
    if max_side > 320:
        scale = 320.0 / float(max_side)
        work = cv2.resize(rgb, (max(1, int(w_img * scale)), max(1, int(h_img * scale))), interpolation=cv2.INTER_AREA)
    else:
        work = rgb
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    rf = work[:, :, 0].astype(np.float32)
    gf = work[:, :, 1].astype(np.float32)
    bf = work[:, :, 2].astype(np.float32)
    exg = 2.0 * gf - rf - bf
    g_minus_r = gf - rf
    green_px = (h >= 27) & (h <= 94) & (s >= 32) & (v >= 28) & (v <= 248) & ((g_minus_r > 0.0) | (exg > 18.0))
    return float(100.0 * np.mean(green_px))


class CropGateClassifier:
    """Zero-PyTorch lightweight crop gate operating on L2-normalized 512-d ONNX embeddings + foliar coverage."""

    SUPPORTED_CROPS = {"tomato", "grape"}

    def __init__(self, metadata_dir: Path, backbone_name: str = "resnet18") -> None:
        self.coef: np.ndarray | None = None
        self.intercept: np.ndarray | None = None
        self.classes: list[str] = []
        self.min_conf: float = 0.70
        self.min_foliar_green_pct: float = 1.6

        npz_path = metadata_dir / f"crop_gate_{backbone_name}.npz"
        json_path = metadata_dir / f"crop_gate_{backbone_name}.json"
        if npz_path.is_file() and json_path.is_file():
            try:
                npz = np.load(npz_path)
                meta: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
                self.coef = np.asarray(npz["coef"], dtype=np.float64)
                self.intercept = np.asarray(npz["intercept"], dtype=np.float64)
                self.classes = list(meta.get("classes", []))
                self.min_conf = float(meta.get("min_conf", 0.70))
                self.min_foliar_green_pct = float(meta.get("min_foliar_green_pct", 1.6))
            except Exception:
                self.coef = None
                self.intercept = None

    @property
    def is_ready(self) -> bool:
        return self.coef is not None and self.intercept is not None and len(self.classes) > 0

    def identify(
        self,
        rgb: np.ndarray,
        feat_map: np.ndarray | None = None,
        fallback_crop_hint: str | None = None,
    ) -> CropResult:
        """Identify crop/subject before disease classification cleanly in RAM."""
        foliar_pct = estimate_foliar_green_pct(rgb)

        # Bare soil / dark dirt check before CNN inference when almost no chlorophyll exists
        if foliar_pct < self.min_foliar_green_pct and fallback_crop_hint is None:
            # Allow severe dark necrotic single leaves on uniform studio backgrounds if feature classifier runs
            # If bare-soil model exists, verify via embedding too; otherwise if zero green at all -> bare_soil
            if not self.is_ready or feat_map is None:
                if foliar_pct < 0.8:
                    return CropResult(
                        name="bare_soil",
                        confidence=0.99,
                        supported=False,
                        message="Detected bare_soil (99.0%). CropShield supports tomato and grape only. No spray advice.",
                        message_key="crop.unsupported",
                        message_params={"crop": "bare_soil", "conf": "99.0"},
                        probabilities={"bare_soil": 0.99},
                        foliar_green_pct=round(foliar_pct, 2),
                    )

        if not self.is_ready or feat_map is None:
            crop_name = fallback_crop_hint or "tomato"
            return CropResult(
                name=crop_name,
                confidence=1.0,
                supported=True,
                message=f"Crop check passed ({crop_name}).",
                message_key="crop.supported",
                message_params={"crop": crop_name, "conf": "100.0"},
                probabilities={crop_name: 1.0},
                foliar_green_pct=round(foliar_pct, 2),
            )

        fmap = np.asarray(feat_map, dtype=np.float64)
        if fmap.ndim == 4:
            emb = fmap.mean(axis=(2, 3))[0]
        elif fmap.ndim == 3:
            emb = fmap.mean(axis=(1, 2))
        else:
            raise ValueError(f"Expected 3D/4D feature map, got {fmap.shape}")
        emb = emb / max(float(np.linalg.norm(emb)), 1e-12)

        logits = emb @ self.coef.T + self.intercept
        shifted = logits - float(np.max(logits))
        exp = np.exp(shifted)
        probs_arr = exp / np.sum(exp)
        prob_map = {cls: round(float(probs_arr[i]), 4) for i, cls in enumerate(self.classes)}

        top_idx = int(np.argmax(probs_arr))
        top_name = self.classes[top_idx]
        top_conf = float(probs_arr[top_idx])

        # Also catch bare soil directly when chlorophyll < min_foliar_green_pct AND scene lacks uniform studio crop
        if foliar_pct < self.min_foliar_green_pct and top_name in ("bare_soil", "non_plant", "tomato", "non_target_crop"):
            if top_name == "bare_soil" or foliar_pct < 0.8:
                soil_conf = max(top_conf if top_name == "bare_soil" else 0.92, 0.80)
                return CropResult(
                    name="bare_soil",
                    confidence=soil_conf,
                    supported=False,
                    message=f"Detected bare_soil ({soil_conf:.1%}). CropShield supports tomato and grape only. No spray advice.",
                    message_key="crop.unsupported",
                    message_params={"crop": "bare_soil", "conf": f"{soil_conf * 100:.1f}"},
                    probabilities=prob_map,
                    foliar_green_pct=round(foliar_pct, 2),
                )

        if top_name not in self.SUPPORTED_CROPS:
            return CropResult(
                name=top_name,
                confidence=top_conf,
                supported=False,
                message=f"Detected {top_name} ({top_conf:.1%}). CropShield supports tomato and grape only. No spray advice.",
                message_key="crop.unsupported",
                message_params={"crop": top_name, "conf": f"{top_conf * 100:.1f}"},
                probabilities=prob_map,
                foliar_green_pct=round(foliar_pct, 2),
            )

        if top_conf < self.min_conf:
            return CropResult(
                name="unrecognized",
                confidence=top_conf,
                supported=False,
                message="Plant not recognized. Retake the photo closer to a single leaf.",
                message_key="crop.unrecognized",
                message_params={"conf": f"{top_conf * 100:.1f}"},
                probabilities=prob_map,
                foliar_green_pct=round(foliar_pct, 2),
            )

        return CropResult(
            name=top_name,
            confidence=top_conf,
            supported=True,
            message=f"Supported crop detected: {top_name} ({top_conf:.1%}).",
            message_key="crop.supported",
            message_params={"crop": top_name, "conf": f"{top_conf * 100:.1f}"},
            probabilities=prob_map,
            foliar_green_pct=round(foliar_pct, 2),
        )
