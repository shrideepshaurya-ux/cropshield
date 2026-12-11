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
from src.calibration.conformal import load_conformal_metadata, predict_conformal_set
from src.crop_gate.identify import CropGateClassifier, CropResult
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
from src.inference.explainability import compute_cam_overlay, patch_resnet_onnx_for_cam
from src.ood.detector import check_reliability_gate
from src.severity.field_preprocess import build_tta_views, isolate_leaf_foreground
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
        self._fc_weights: np.ndarray | None = None
        self._cam_enabled: bool = False
        self._field_adapter_coef: np.ndarray | None = None
        self._field_adapter_intercept: np.ndarray | None = None
        self._field_adapter_coef_ood: np.ndarray | None = None
        self._field_adapter_intercept_ood: float | None = None
        self._field_adapter_thresholds: dict[str, float] | None = None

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

        adapter_npz = self.repo_root / "models" / "metadata" / f"field_adapter_{self.backbone_name}.npz"
        adapter_json = self.repo_root / "models" / "metadata" / f"field_adapter_{self.backbone_name}.json"
        if adapter_npz.is_file() and adapter_json.is_file():
            try:
                npz = np.load(adapter_npz)
                meta = json.loads(adapter_json.read_text(encoding="utf-8"))
                self._field_adapter_coef = np.asarray(npz["coef"], dtype=np.float64)
                self._field_adapter_intercept = np.asarray(npz["intercept"], dtype=np.float64)
                if "coef_ood_sink" in npz and "intercept_ood_sink" in npz:
                    self._field_adapter_coef_ood = np.asarray(npz["coef_ood_sink"], dtype=np.float64)
                    self._field_adapter_intercept_ood = float(np.asarray(npz["intercept_ood_sink"]).ravel()[0])
                self._field_adapter_thresholds = {
                    k: float(v) for k, v in meta.get("thresholds", {}).items()
                }
            except Exception:
                self._field_adapter_coef = None
                self._field_adapter_intercept = None
                self._field_adapter_coef_ood = None
                self._field_adapter_intercept_ood = None
                self._field_adapter_thresholds = None

    def _load_weights(self) -> None:
        onnx_path = self.repo_root / "models" / "exported" / f"{self.backbone_name}.onnx"
        ckpt_path = self.repo_root / "models" / "checkpoints" / f"{self.backbone_name}_best.pt"

        if onnx_path.is_file():
            try:
                import onnxruntime as ort

                raw_onnx = onnx_path.read_bytes()
                patched_onnx, fc_w, feat_name = patch_resnet_onnx_for_cam(raw_onnx)
                if fc_w is not None and feat_name is not None:
                    self._ort_session = ort.InferenceSession(
                        patched_onnx, providers=["CPUExecutionProvider"]
                    )
                    self._fc_weights = fc_w
                    self._cam_enabled = True
                else:
                    self._ort_session = ort.InferenceSession(
                        raw_onnx, providers=["CPUExecutionProvider"]
                    )
                self.backend = "onnxruntime"
                return
            except Exception:
                self._ort_session = None
                self._cam_enabled = False
                self._fc_weights = None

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
        logits, latency_ms, _ = self.predict_logits_with_cam(rgb)
        return logits, latency_ms

    def predict_logits_with_cam(
        self, rgb: np.ndarray
    ) -> tuple[np.ndarray, float, np.ndarray | None]:
        """Run single-image forward pass returning (logits_1d, latency_ms, feat_map_chw_or_None)."""
        if not self.is_ready:
            raise RuntimeError(
                f"No trained weights found for '{self.backbone_name}'. Run Kaggle Step 4 "
                f"and place models/exported/{self.backbone_name}.onnx or "
                f"models/checkpoints/{self.backbone_name}_best.pt."
            )

        tensor = preprocess_rgb_for_imagenet(rgb, image_size=self.image_size)
        feat_map: np.ndarray | None = None
        t0 = time.perf_counter()
        if self.backend == "onnxruntime":
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: tensor})
            logits = np.asarray(outputs[0][0], dtype=np.float64)
            if self._cam_enabled and len(outputs) >= 2:
                feat_map = np.asarray(outputs[1], dtype=np.float32)
        else:
            import torch

            with torch.no_grad():
                out = self._torch_model(torch.from_numpy(tensor))
                logits = out[0].cpu().numpy().astype(np.float64)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return logits, latency_ms, feat_map

    @property
    def has_field_adapter(self) -> bool:
        """Whether L2-normalized single-site field-adapted classification head weights are loaded."""
        return (
            self._field_adapter_coef is not None
            and self._field_adapter_intercept is not None
        )

    def adapt_logits_from_feat_map(self, feat_map: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 512-d single-site field-adapted logits from pre-GAP feature map."""
        if not self.has_field_adapter:
            raise RuntimeError("Field adapter weights are not loaded.")
        fmap = np.asarray(feat_map, dtype=np.float64)
        if fmap.ndim == 4:
            emb = fmap.mean(axis=(2, 3))[0]
        elif fmap.ndim == 3:
            emb = fmap.mean(axis=(1, 2))
        else:
            raise ValueError(f"Expected 3D or 4D feature map, got shape {fmap.shape}")
        emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
        return emb @ self._field_adapter_coef.T + self._field_adapter_intercept

    def adapt_ood_sink_logit(self, feat_map: np.ndarray) -> float | None:
        """Compute optional 15th OOD/soil-sink logit from pre-GAP feature map."""
        if self._field_adapter_coef_ood is None or self._field_adapter_intercept_ood is None:
            return None
        fmap = np.asarray(feat_map, dtype=np.float64)
        if fmap.ndim == 4:
            emb = fmap.mean(axis=(2, 3))[0]
        elif fmap.ndim == 3:
            emb = fmap.mean(axis=(1, 2))
        else:
            return None
        emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
        return float(emb @ self._field_adapter_coef_ood + self._field_adapter_intercept_ood)


@dataclass
class PipelineOutput:
    """Complete structured output from the risk-aware sprayer pipeline."""

    model_ready: bool
    quality: QualityResult
    crop_result: CropResult | None = None
    reliability: dict[str, Any] = field(default_factory=dict)
    top_predictions: list[dict[str, Any]] = field(default_factory=list)
    severity: AffectedAreaResult | None = None
    weather: WeatherContext | None = None
    decision: DecisionResult | None = None
    advisory: dict[str, Any] = field(default_factory=dict)
    relay: RelayCommandResult | None = None
    latency_ms: float | None = None
    backend: str = "none"
    cam_overlay_rgb: np.ndarray | None = None
    cam_meta: dict[str, Any] = field(default_factory=dict)
    conformal: dict[str, Any] = field(default_factory=dict)
    field_preprocess_info: dict[str, Any] = field(default_factory=dict)
    field_adapter_info: dict[str, Any] = field(default_factory=dict)


class SprayerPipeline:
    """Orchestrates all pipeline stages cleanly in memory (uploads never saved)."""

    def __init__(
        self,
        repo_root: Path | None = None,
        backbone_name: str | None = None,
        predictor: Any | None = None,
        serial_port: str | None = None,
        dry_run: bool = True,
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
        self.crop_gate = CropGateClassifier(
            self.repo_root / "models" / "metadata",
            getattr(self.predictor, "backbone_name", chosen_backbone),
        )
        self.relay_controller = WaterRelayController(serial_port=serial_port, dry_run=dry_run)
        self.conformal_meta = load_conformal_metadata(
            self.repo_root / "models" / "metadata",
            getattr(self.predictor, "backbone_name", chosen_backbone),
        )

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
        field_mode: bool = False,
        use_field_adapter: bool = True,
        use_crop_gate: bool = True,
        relay_serial_port: str | None = None,
        relay_dry_run: bool = True,
        tank_litres: float = 15.0,
        area_value: float | None = None,
        area_unit: str = "acre",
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

        weather_ctx = evaluate_weather_rules(weather_data, self.weather_cfg_path)

        active_relay = (
            WaterRelayController(serial_port=relay_serial_port, dry_run=relay_dry_run)
            if (relay_serial_port or not relay_dry_run)
            else self.relay_controller
        )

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
                quality_reason_keys=[{"key": quality.user_message_key, "params": quality.user_message_params}],
            )
            advisory = lookup_advisory(
                None,
                abstained=True,
                csv_path=self.advisory_csv_path,
                quality_passed=False,
                crop_supported=True,
                action=decision.action,
                tank_litres=tank_litres,
                area_value=area_value,
                area_unit=area_unit,
            )
            relay = active_relay.evaluate_and_actuate(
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

        # Optional wild-field background isolation (GrabCut + ExG) before severity & inference
        model_rgb = quality.rgb_array
        field_info: dict[str, Any] = {"applied": False, "field_mode": field_mode}
        if field_mode:
            iso_rgb, _mask, iso_meta = isolate_leaf_foreground(quality.rgb_array, crop_to_leaf=True)
            model_rgb = iso_rgb
            field_info = {**iso_meta, "field_mode": True}

        # Stage 6 (pre-check): Affected-area overlay runs cleanly in OpenCV
        severity = estimate_affected_leaf_area(quality.rgb_array, suppress_nonleaf_bg=field_mode)

        if not self.predictor.is_ready:
            decision = DecisionResult(
                action=ACTION_EXPERT,
                action_key="act.expert_verification",
                reasons=[
                    "Trained model checkpoint/ONNX weights are not loaded yet. "
                    "Run Step 4 on Kaggle GPU and place exported weights under models/."
                ],
                reason_keys=[{"key": "dec.model_not_ready", "params": {}}],
                pump_allowed=False,
                abstained=True,
            )
            advisory = lookup_advisory(
                None,
                abstained=True,
                csv_path=self.advisory_csv_path,
                quality_passed=True,
                crop_supported=True,
                action=decision.action,
                tank_litres=tank_litres,
                area_value=area_value,
                area_unit=area_unit,
            )
            relay = active_relay.evaluate_and_actuate(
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
                field_preprocess_info=field_info,
            )

        # Stages 3, 4, 5: Predict logits (+ pre-GAP Crop Gate, 4-crop TTA, & 512-d debiased field adapter)
        feat_map: np.ndarray | None = None
        adapter_available = bool(getattr(self.predictor, "has_field_adapter", False))
        adapter_applied = False
        adapted_view_logits: list[np.ndarray] = []
        adapted_sink_logits: list[float] = []

        if hasattr(self.predictor, "predict_logits_with_cam"):
            if field_mode:
                tta_views = build_tta_views(model_rgb)
                view_logits = []
                total_ms = 0.0
                for idx, v_img in enumerate(tta_views):
                    l_v, ms_v, fmap_v = self.predictor.predict_logits_with_cam(v_img)
                    view_logits.append(l_v)
                    total_ms += ms_v
                    if idx == 0:
                        feat_map = fmap_v
                    if use_field_adapter and adapter_available and fmap_v is not None:
                        adapted_view_logits.append(self.predictor.adapt_logits_from_feat_map(fmap_v))
                        s_log = self.predictor.adapt_ood_sink_logit(fmap_v)
                        if s_log is not None:
                            adapted_sink_logits.append(s_log)
                raw_logits = np.mean(np.stack(view_logits, axis=0), axis=0)
                latency_ms = total_ms
            else:
                raw_logits, latency_ms, feat_map = self.predictor.predict_logits_with_cam(model_rgb)
                if use_field_adapter and adapter_available and feat_map is not None:
                    adapted_view_logits.append(self.predictor.adapt_logits_from_feat_map(feat_map))
                    s_log = self.predictor.adapt_ood_sink_logit(feat_map)
                    if s_log is not None:
                        adapted_sink_logits.append(s_log)
        else:
            raw_logits, latency_ms = self.predictor.predict_logits(model_rgb)

        # Stage 2.5 Gate: Pre-classifier Crop-Identification & Bare-Soil Gate (always runs on unmasked photo!)
        crop_result: CropResult | None = None
        if use_crop_gate:
            crop_feat_map = feat_map
            if field_mode and hasattr(self.predictor, "predict_logits_with_cam"):
                _, _, crop_feat_map = self.predictor.predict_logits_with_cam(quality.rgb_array)
            crop_result = self.crop_gate.identify(
                quality.rgb_array,
                feat_map=crop_feat_map,
            )
            if not crop_result.supported:
                decision = DecisionResult(
                    action=ACTION_EXPERT,
                    action_key="act.expert_verification",
                    reasons=[crop_result.message],
                    reason_keys=[{"key": crop_result.message_key, "params": crop_result.message_params}],
                    pump_allowed=False,
                    abstained=True,
                )
                advisory = lookup_advisory(
                    None,
                    abstained=True,
                    csv_path=self.advisory_csv_path,
                    quality_passed=True,
                    crop_supported=False,
                    action=decision.action,
                    tank_litres=tank_litres,
                    area_value=area_value,
                    area_unit=area_unit,
                )
                relay = active_relay.evaluate_and_actuate(
                    action=decision.action, quality_passed=True, abstained=True
                )
                gate_cfg = self.cal_cfg["reliability_gate"]
                base_rel_blk = check_reliability_gate(
                    logits_1d=raw_logits,
                    temperature=self.predictor.temperature,
                    max_normalized_entropy=float(gate_cfg.get("max_normalized_entropy", 0.45)),
                    min_confidence=float(gate_cfg.get("min_confidence", 0.55)),
                    max_ood_energy=float(gate_cfg.get("max_ood_energy", -3.0)),
                )
                base_probs_blk = base_rel_blk["probs"]
                base_idx_blk = int(np.argmax(base_probs_blk))
                return PipelineOutput(
                    model_ready=True,
                    quality=quality,
                    crop_result=crop_result,
                    reliability={
                        "reliable": False,
                        "abstain": True,
                        "normalized_entropy": float(base_rel_blk["normalized_entropy"]),
                        "max_confidence": float(crop_result.confidence),
                        "ood_energy": float(base_rel_blk["ood_energy"]),
                        "message": crop_result.message,
                        "message_key": crop_result.message_key,
                        "message_params": crop_result.message_params,
                        "reason_keys": [],
                    },
                    top_predictions=[],
                    severity=severity,
                    weather=weather_ctx,
                    decision=decision,
                    advisory=advisory,
                    relay=relay,
                    latency_ms=round(latency_ms, 2),
                    backend=self.predictor.backend,
                    field_preprocess_info=field_info,
                    field_adapter_info={
                        "requested": bool(use_field_adapter),
                        "available": adapter_available,
                        "applied": False,
                        "blocked_by_crop_gate": True,
                        "baseline_class": self.predictor.classes[base_idx_blk],
                        "baseline_confidence": float(base_probs_blk[base_idx_blk]),
                        "baseline_reliable": bool(base_rel_blk["reliable"]),
                    },
                )

        gate_cfg = self.cal_cfg["reliability_gate"]
        base_rel = check_reliability_gate(
            logits_1d=raw_logits,
            temperature=self.predictor.temperature,
            max_normalized_entropy=float(gate_cfg.get("max_normalized_entropy", 0.45)),
            min_confidence=float(gate_cfg.get("min_confidence", 0.55)),
            max_ood_energy=float(gate_cfg.get("max_ood_energy", -3.0)),
        )
        base_probs = base_rel["probs"]
        base_top_idx = int(np.argmax(base_probs))

        if use_field_adapter and adapted_view_logits:
            logits = np.mean(np.stack(adapted_view_logits, axis=0), axis=0)
            adapter_applied = True
            a_thr = getattr(self.predictor, "_field_adapter_thresholds", None) or {}
            a_temp = float(a_thr.get("temperature", 1.0))
            reliability = check_reliability_gate(
                logits_1d=logits,
                temperature=a_temp,
                max_normalized_entropy=float(a_thr.get("max_normalized_entropy", 0.28)),
                min_confidence=float(a_thr.get("min_confidence", 0.80)),
                max_ood_energy=float(a_thr.get("max_ood_energy", -4.8)),
            )
            if adapted_sink_logits:
                mean_sink = float(np.mean(adapted_sink_logits))
                l15 = np.append(logits, mean_sink) / max(a_temp, 1e-6)
                l15_shift = l15 - np.max(l15)
                p15 = np.exp(l15_shift) / np.sum(np.exp(l15_shift))
                sink_prob = float(p15[-1])
                max_sink_p = float(a_thr.get("max_ood_sink_prob", 0.20))
                if sink_prob > max_sink_p or int(np.argmax(p15)) == len(l15) - 1:
                    reliability["reliable"] = False
                    reliability["abstain"] = True
                    reliability["message_key"] = "ood.sink_triggered"
                    reliability["message_params"] = {
                        "prob": f"{sink_prob:.2f}",
                        "max": f"{max_sink_p:.2f}",
                    }
                    reliability["reason_keys"] = [
                        {
                            "key": "ood.sink_triggered",
                            "params": {"prob": f"{sink_prob:.2f}", "max": f"{max_sink_p:.2f}"},
                        }
                    ]
                    reliability["message"] = (
                        f"Debiased adapter OOD/non-target sink triggered ({sink_prob:.2f} > {max_sink_p:.2f}); "
                        "withholding disease label and pump actuation."
                    )
        else:
            logits = raw_logits
            reliability = base_rel

        field_adapter_info = {
            "requested": bool(use_field_adapter),
            "available": adapter_available,
            "applied": adapter_applied,
            "baseline_class": self.predictor.classes[base_top_idx],
            "baseline_confidence": float(base_probs[base_top_idx]),
            "baseline_reliable": bool(base_rel["reliable"]),
        }

        probs = reliability["probs"]
        order = np.argsort(probs)[::-1][:3]
        top_preds = [
            {"class_name": self.predictor.classes[int(i)], "probability": float(probs[int(i)])}
            for i in order
        ]

        if top_preds and crop_result is not None and crop_result.supported and reliability["reliable"]:
            diagnosis_crop = top_preds[0]["class_name"].partition("___")[0].lower()
            if diagnosis_crop != crop_result.name:
                reliability.update(
                    reliable=False,
                    abstain=True,
                    message="The crop gate and disease classifier disagree on the crop.",
                    reason_keys=[{"key": "crop.classifier_disagreement", "params": {}}],
                )

        # Build exact Grad-CAM visual overlay for top predicted class when available
        cam_overlay_rgb: np.ndarray | None = None
        cam_meta: dict[str, Any] = {}
        fc_w = (
            getattr(self.predictor, "_field_adapter_coef", None)
            if adapter_applied
            else getattr(self.predictor, "_fc_weights", None)
        )
        if feat_map is not None and fc_w is not None and len(order) > 0:
            try:
                cam_overlay_rgb, _cam_raw, cam_meta = compute_cam_overlay(
                    model_rgb, feat_map, fc_w, int(order[0])
                )
            except Exception:
                cam_overlay_rgb = None
                cam_meta = {}

        # The calibration target does not guarantee coverage under field shift.
        conformal_info: dict[str, Any] = {}
        if self.conformal_meta and "conformal_fit" in self.conformal_meta:
            c_fit = self.conformal_meta["conformal_fit"]
            conformal_info = predict_conformal_set(
                probs_1d=probs,
                class_names=self.predictor.classes,
                prob_cutoff=float(c_fit["prob_cutoff"]),
            )
            conformal_info["target_coverage"] = float(c_fit.get("target_coverage", 0.95))

        abstained = bool(reliability["abstain"])
        top_class = top_preds[0]["class_name"] if (not abstained and top_preds) else None

        if (
            not abstained and crop_result is not None and crop_result.supported
            and weather_data is None and latitude is not None and longitude is not None
        ):
            weather_data = fetch_open_meteo_weather(
                latitude=latitude, longitude=longitude, config_path=self.weather_cfg_path
            )
            weather_ctx = evaluate_weather_rules(weather_data, self.weather_cfg_path)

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
            weather_reason_keys=weather_ctx.reason_keys,
            reliability_reason_keys=reliability.get("reason_keys"),
        )

        # Stage 9: Official advisory lookup (withheld if abstained or non-intervention)
        advisory = lookup_advisory(
            predicted_class=top_class,
            abstained=abstained,
            csv_path=self.advisory_csv_path,
            quality_passed=True,
            crop_supported=crop_result is not None and crop_result.supported,
            action=decision.action,
            tank_litres=tank_litres,
            area_value=area_value,
            area_unit=area_unit,
        )

        # Stage 10: Hardware relay safety gate
        relay = active_relay.evaluate_and_actuate(
            action=decision.action,
            quality_passed=True,
            abstained=abstained or crop_result is None or not crop_result.supported,
        )

        return PipelineOutput(
            model_ready=True,
            quality=quality,
            crop_result=crop_result,
            reliability=reliability,
            top_predictions=top_preds,
            severity=severity,
            weather=weather_ctx,
            decision=decision,
            advisory=advisory,
            relay=relay,
            latency_ms=round(latency_ms, 2),
            backend=self.predictor.backend,
            cam_overlay_rgb=cam_overlay_rgb,
            cam_meta=cam_meta,
            conformal=conformal_info,
            field_preprocess_info=field_info,
            field_adapter_info=field_adapter_info,
        )
