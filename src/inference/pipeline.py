"""End-to-end in-memory gated inference pipeline supporting ONNX Runtime and PyTorch."""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from src.advisory.lookup import lookup_advisory
from src.data.audit import resolve_repo_root
from src.data.quality import QualityResult, check_image_bytes
from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    DecisionResult,
    decide_action,
    load_decision_policy_config,
)
from src.hardware.relay_controller import RelayCommandResult, WaterRelayController
from src.ood.detector import check_reliability_gate
from src.severity.leaf_area import AffectedAreaResult, estimate_affected_leaf_area
from src.weather.client import WeatherContext, evaluate_weather_rules, fetch_open_meteo_weather

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_rgb_for_imagenet(rgb: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Resize RGB uint8 array and normalize into NCHW float32 tensor."""
    pil_img = Image.fromarray(rgb, mode="RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    nchw = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    return np.ascontiguousarray(nchw, dtype=np.float32)


class ModelPredictor:
    """Inference backend preferring ONNX Runtime on CPU, falling back to PyTorch."""

    def __init__(self, repo_root: Path, backbone_name: str = "resnet18") -> None:
        self.repo_root = repo_root
        self.backbone_name = backbone_name
        self.backend: str = "none"
        self.classes: list[str] = []
        self.image_size: int = 224
        self.temperature: float = 1.0
        self._ort_session: Any = None
        self._torch_model: Any = None

        self._load_metadata()
        self._load_weights()

    def _load_metadata(self) -> None:
        split_path = self.repo_root / "data" / "splits" / "split.json"
        if split_path.is_file():
            split_data = json.loads(split_path.read_text(encoding="utf-8"))
            self.classes = list(split_data["metadata"]["classes"])

        temp_path = self.repo_root / "models" / "metadata" / f"temperature_{self.backbone_name}.json"
        if temp_path.is_file():
            temp_data = json.loads(temp_path.read_text(encoding="utf-8"))
            self.temperature = float(temp_data.get("temperature", 1.0))

    def _load_weights(self) -> None:
        onnx_path = self.repo_root / "models" / "exported" / f"{self.backbone_name}.onnx"
        ckpt_path = self.repo_root / "models" / "checkpoints" / f"{self.backbone_name}_best.pt"

        if onnx_path.is_file():
            try:
                import onnxruntime as ort

                self._ort_session = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"]
                )
                self.backend = "onnxruntime"
                return
            except Exception:
                self._ort_session = None

        if ckpt_path.is_file():
            try:
                import torch
                from src.models.backbones import PlantDiseaseClassifier

                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                self.classes = list(ckpt.get("classes", self.classes))
                self.image_size = int(ckpt.get("image_size", 224))
                model = PlantDiseaseClassifier(
                    backbone_name=ckpt.get("backbone_name", self.backbone_name),
                    num_classes=len(self.classes),
                    pretrained=False,
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self._torch_model = model
                self.backend = "pytorch"
            except Exception:
                self._torch_model = None

    @property
    def is_ready(self) -> bool:
        return self.backend in ("onnxruntime", "pytorch") and len(self.classes) > 0

    def predict_logits(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Run single-image forward pass in memory and return (logits_1d, latency_ms)."""
        if not self.is_ready:
            raise RuntimeError(
                f"No trained weights found for '{self.backbone_name}'. Run Kaggle Step 4 "
                f"and place models/exported/{self.backbone_name}.onnx or "
                f"models/checkpoints/{self.backbone_name}_best.pt."
            )

        tensor = preprocess_rgb_for_imagenet(rgb, image_size=self.image_size)
        t0 = time.perf_counter()
        if self.backend == "onnxruntime":
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: tensor})
            logits = np.asarray(outputs[0][0], dtype=np.float64)
        else:
            import torch

            with torch.no_grad():
                out = self._torch_model(torch.from_numpy(tensor))
                logits = out[0].cpu().numpy().astype(np.float64)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return logits, latency_ms


@dataclass
class PipelineOutput:
    """Complete structured output from the risk-aware sprayer pipeline."""

    model_ready: bool
    quality: QualityResult
    reliability: dict[str, Any] = field(default_factory=dict)
    top_predictions: list[dict[str, Any]] = field(default_factory=list)
    severity: AffectedAreaResult | None = None
    weather: WeatherContext | None = None
    decision: DecisionResult | None = None
    advisory: dict[str, Any] = field(default_factory=dict)
    relay: RelayCommandResult | None = None
    latency_ms: float | None = None
    backend: str = "none"


class SprayerPipeline:
    """Orchestrates all 10 pipeline stages cleanly in memory (uploads never saved)."""

    def __init__(
        self,
        repo_root: Path | None = None,
        backbone_name: str | None = None,
        predictor: Any | None = None,
    ) -> None:
        self.repo_root = repo_root or resolve_repo_root()
        with (self.repo_root / "configs" / "calibration.yaml").open("r", encoding="utf-8") as h:
            self.cal_cfg = yaml.safe_load(h)
        self.policy_cfg = load_decision_policy_config(
            self.repo_root / "configs" / "decision_policy.yaml"
        )
        self.weather_cfg_path = self.repo_root / "configs" / "weather_rules.yaml"
        self.advisory_csv_path = self.repo_root / "configs" / "advisory.csv"

        chosen_backbone = backbone_name or self._auto_select_backbone()
        self.predictor = predictor if predictor is not None else ModelPredictor(self.repo_root, chosen_backbone)
        self.relay_controller = WaterRelayController(dry_run=True)

    def _auto_select_backbone(self) -> str:
        comp_path = self.repo_root / "models" / "metadata" / "val_model_comparison.json"
        if comp_path.is_file():
            data = json.loads(comp_path.read_text(encoding="utf-8"))
            if data.get("selected_backbone"):
                return str(data["selected_backbone"])
        return "resnet18"

    def run_bytes(
        self,
        image_bytes: bytes,
        filename: str = "upload.jpg",
        weather_data: dict[str, Any] | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
    ) -> PipelineOutput:
        """Execute full gated pipeline from raw uploaded bytes (in memory only)."""
        q_cfg = self.cal_cfg["quality_check"]
        quality = check_image_bytes(
            image_bytes,
            filename=filename,
            max_file_size_mb=float(q_cfg.get("max_file_size_mb", 15.0)),
            min_width=int(q_cfg.get("min_width", 64)),
            min_height=int(q_cfg.get("min_height", 64)),
            min_laplacian_var=float(q_cfg.get("min_laplacian_var", 40.0)),
            min_brightness=float(q_cfg.get("min_brightness", 25.0)),
            max_brightness=float(q_cfg.get("max_brightness", 240.0)),
            min_pixel_std=float(q_cfg.get("min_pixel_std", 8.0)),
        )

        if weather_data is None and latitude is not None and longitude is not None:
            weather_data = fetch_open_meteo_weather(
                latitude=latitude, longitude=longitude, config_path=self.weather_cfg_path
            )
        weather_ctx = evaluate_weather_rules(weather_data, self.weather_cfg_path)

        # Stage 2 gate: Failed image quality -> immediate retake decision, pump OFF, no advisory
        if not quality.passed or quality.rgb_array is None:
            decision = decide_action(
                probs=None,
                class_names=self.predictor.classes,
                quality_passed=False,
                reliability_passed=False,
                affected_area_pct=None,
                weather_status=weather_ctx.status,
                quality_message=quality.user_message,
                policy_cfg=self.policy_cfg,
            )
            advisory = lookup_advisory(None, abstained=True, csv_path=self.advisory_csv_path)
            relay = self.relay_controller.evaluate_and_actuate(
                action=decision.action, quality_passed=False, abstained=True
            )
            return PipelineOutput(
                model_ready=self.predictor.is_ready,
                quality=quality,
                weather=weather_ctx,
                decision=decision,
                advisory=advisory,
                relay=relay,
                backend=self.predictor.backend,
            )

        # Stage 6 (pre-check): Affected-area overlay runs cleanly in OpenCV
        severity = estimate_affected_leaf_area(quality.rgb_array)

        if not self.predictor.is_ready:
            decision = DecisionResult(
                action=ACTION_EXPERT,
                reasons=[
                    "Trained model checkpoint/ONNX weights are not loaded yet. "
                    "Run Step 4 on Kaggle GPU and place exported weights under models/."
                ],
                pump_allowed=False,
                abstained=True,
            )
            advisory = lookup_advisory(None, abstained=True, csv_path=self.advisory_csv_path)
            relay = self.relay_controller.evaluate_and_actuate(
                action=decision.action, quality_passed=True, abstained=True
            )
            return PipelineOutput(
                model_ready=False,
                quality=quality,
                severity=severity,
                weather=weather_ctx,
                decision=decision,
                advisory=advisory,
                relay=relay,
                backend=self.predictor.backend,
            )

        # Stages 3, 4, 5: Predict logits, temperature scale, check reliability & OOD gate
        logits, latency_ms = self.predictor.predict_logits(quality.rgb_array)
        gate_cfg = self.cal_cfg["reliability_gate"]
        reliability = check_reliability_gate(
            logits_1d=logits,
            temperature=self.predictor.temperature,
            max_normalized_entropy=float(gate_cfg.get("max_normalized_entropy", 0.45)),
            min_confidence=float(gate_cfg.get("min_confidence", 0.55)),
            max_ood_energy=float(gate_cfg.get("max_ood_energy", -3.0)),
        )
        probs = reliability["probs"]
        order = np.argsort(probs)[::-1][:3]
        top_preds = [
            {"class_name": self.predictor.classes[int(i)], "probability": float(probs[int(i)])}
            for i in order
        ]

        abstained = bool(reliability["abstain"])
        top_class = top_preds[0]["class_name"] if (not abstained and top_preds) else None

        # Stage 8: Expected-loss decision policy
        decision = decide_action(
            probs=probs,
            class_names=self.predictor.classes,
            quality_passed=True,
            reliability_passed=bool(reliability["reliable"]),
            affected_area_pct=severity.affected_area_pct,
            weather_status=weather_ctx.status,
            weather_reasons=weather_ctx.reasons,
            reliability_message=reliability["message"],
            policy_cfg=self.policy_cfg,
        )

        # Stage 9: Official advisory lookup (withheld if abstained)
        advisory = lookup_advisory(
            predicted_class=top_class, abstained=abstained, csv_path=self.advisory_csv_path
        )

        # Stage 10: Hardware relay safety gate
        relay = self.relay_controller.evaluate_and_actuate(
            action=decision.action, quality_passed=True, abstained=abstained
        )

        return PipelineOutput(
            model_ready=True,
            quality=quality,
            reliability=reliability,
            top_predictions=top_preds,
            severity=severity,
            weather=weather_ctx,
            decision=decision,
            advisory=advisory,
            relay=relay,
            latency_ms=round(latency_ms, 2),
            backend=self.predictor.backend,
        )
