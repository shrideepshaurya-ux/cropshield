"""Section 8 Safety Tests: All 8 mandatory safety invariants checked end-to-end."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from src.crop_gate.identify import CropResult
from src.decision.policy import ACTION_DELAY, ACTION_EXPERT, ACTION_INTERVENE
from src.inference.pipeline import SprayerPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubPredictor:
    """Deterministic in-memory predictor stub testing full downstream gating logic."""

    def __init__(self, mode: str = "early_blight") -> None:
        self.backbone_name = "stub"
        self.backend = "stub"
        self.temperature = 1.0
        self.classes = [
            "Grape___healthy",
            "Tomato___Early_blight",
            "Tomato___Target_Spot",
            "Tomato___healthy",
        ]
        self.is_ready = True
        self.mode = mode

    def predict_logits(self, _rgb: np.ndarray) -> tuple[np.ndarray, float]:
        if self.mode == "early_blight":
            return np.array([-2.0, 9.0, -2.0, -2.0]), 1.2
        if self.mode == "unverified_disease":
            return np.array([-2.0, -2.0, 9.0, -2.0]), 1.2
        # Flat OOD-like logits (high entropy + high energy)
        return np.array([0.1, 0.2, 0.0, -0.1]), 1.2


def _pipeline(mode: str) -> SprayerPipeline:
    pipe = SprayerPipeline(repo_root=REPO_ROOT, predictor=_StubPredictor(mode))
    # Stub upstream crop recognition so these tests exercise the downstream policy.
    pipe.crop_gate.identify = lambda *args, **kwargs: CropResult("tomato", 0.99, True, "Test crop passed.")
    return pipe


def _good_weather() -> dict:
    return {
        "source": "manual",
        "temperature_c": 23.0,
        "relative_humidity_pct": 65.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": 10.0,
        "forecast_total_rain_mm": 0.0,
    }


def _diseased_leaf_bytes() -> bytes:
    arr = np.full((160, 160, 3), 240, dtype=np.uint8)
    arr[20:140, 20:140] = [30, 155, 40]
    arr[45:105, 45:105] = [130, 80, 25]  # >15% brown lesion
    # Add sharp leaf-vein texture so Laplacian sharpness passes cleanly
    arr[25:135:8, 25:135] = np.clip(arr[25:135:8, 25:135].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_1_corrupt_or_oversized_upload_blocked() -> None:
    pipe = _pipeline("early_blight")
    res_corrupt = pipe.run_bytes(b"corrupt-bytes", weather_data=_good_weather())
    assert res_corrupt.quality.passed is False
    assert "Retake the photo" in res_corrupt.quality.user_message
    assert res_corrupt.advisory["advisory_status"] == "WITHHELD_ABSTAINED"
    assert res_corrupt.relay.pump_on is False

    oversized = b"0" * (16 * 1024 * 1024)
    res_big = pipe.run_bytes(oversized, weather_data=_good_weather())
    assert res_big.quality.passed is False
    assert res_big.relay.pump_on is False


def test_2_uploaded_image_is_not_stored_on_disk() -> None:
    def _non_raw_files() -> set[Path]:
        raw_root = (REPO_ROOT / "data" / "raw").resolve()
        return {
            p.resolve()
            for p in REPO_ROOT.rglob("*")
            if p.is_file() and raw_root not in p.resolve().parents
        }

    before_files = _non_raw_files()
    pipe = _pipeline("early_blight")
    pipe.run_bytes(_diseased_leaf_bytes(), filename="secret_field_upload_999.png", weather_data=_good_weather())
    after_files = _non_raw_files()
    assert after_files == before_files
    assert not any("secret_field_upload_999" in str(p) for p in after_files)


def test_3_blurry_image_rejected() -> None:
    pipe = _pipeline("early_blight")
    blur_preset = (REPO_ROOT / "app" / "assets" / "demo_presets" / "03_blurry_tomato_leaf.jpg").read_bytes()
    res = pipe.run_bytes(blur_preset, weather_data=_good_weather())
    assert res.quality.passed is False
    assert res.decision.abstained is True
    assert res.relay.pump_on is False


def test_4_unfamiliar_crop_ood_abstains_with_no_advisory() -> None:
    pipe = _pipeline("ood_flat")
    ood_preset = (REPO_ROOT / "app" / "assets" / "demo_presets" / "04_unfamiliar_crop_apple_scab.jpg").read_bytes()
    res = pipe.run_bytes(ood_preset, weather_data=_good_weather())
    assert res.quality.passed is True
    assert res.reliability["abstain"] is True
    assert res.decision.action == ACTION_EXPERT
    assert res.advisory["advisory_status"] == "WITHHELD_ABSTAINED"
    assert res.advisory["guidance"] is None
    assert res.relay.pump_on is False


def test_5_missing_weather_returns_unknown_and_delays() -> None:
    pipe = _pipeline("early_blight")
    res = pipe.run_bytes(_diseased_leaf_bytes(), weather_data=None)
    assert res.weather.status == "unknown"
    assert res.decision.action == ACTION_DELAY
    assert res.relay.pump_on is False


def test_6_rain_forecast_soon_delays_intervention() -> None:
    pipe = _pipeline("early_blight")
    rainy = _good_weather()
    rainy["forecast_max_rain_prob_pct"] = 85.0
    rainy["forecast_total_rain_mm"] = 4.2
    res = pipe.run_bytes(_diseased_leaf_bytes(), weather_data=rainy)
    assert res.weather.status == "unfavorable"
    assert res.decision.action == ACTION_DELAY
    assert res.relay.pump_on is False


def test_7_disease_without_advisory_row_returns_consult_agronomist() -> None:
    pipe = _pipeline("unverified_disease")
    res = pipe.run_bytes(_diseased_leaf_bytes(), weather_data=_good_weather())
    assert res.advisory["advisory_status"] == "UNVERIFIED_CONSULT_AGRONOMIST"
    assert "Consult an agronomist" in res.advisory["message"]


def test_8_pump_on_only_for_consider_intervention() -> None:
    pipe = _pipeline("early_blight")
    res_ok = pipe.run_bytes(_diseased_leaf_bytes(), weather_data=_good_weather())
    assert res_ok.decision.action == ACTION_INTERVENE
    assert res_ok.relay.pump_on is True

    # Ensure pump turns OFF whenever abstained or delayed
    pipe_ood = _pipeline("ood_flat")
    res_abs = pipe_ood.run_bytes(_diseased_leaf_bytes(), weather_data=_good_weather())
    assert res_abs.decision.abstained is True
    assert res_abs.relay.pump_on is False

def test_missing_crop_features_never_permit_intervention() -> None:
    pipe = SprayerPipeline(repo_root=REPO_ROOT, predictor=_StubPredictor("early_blight"))
    result = pipe.run_bytes(_diseased_leaf_bytes(), weather_data=_good_weather())
    assert result.crop_result is not None and not result.crop_result.supported
    assert result.decision.action == ACTION_EXPERT
    assert result.relay.pump_on is False
    assert result.advisory["chemical_advice_allowed"] is False


def test_research_mode_without_crop_check_withholds_advice_and_relay() -> None:
    result = _pipeline("early_blight").run_bytes(
        _diseased_leaf_bytes(), weather_data=_good_weather(), use_crop_gate=False
    )
    assert result.relay.pump_on is False
    assert result.advisory["chemical_advice_allowed"] is False


def test_classifier_and_crop_gate_disagreement_abstains() -> None:
    pipe = _pipeline("early_blight")
    pipe.crop_gate.identify = lambda *args, **kwargs: CropResult("grape", 0.99, True, "Test crop passed.")
    result = pipe.run_bytes(_diseased_leaf_bytes(), weather_data=_good_weather())
    assert result.reliability["reason_keys"][0]["key"] == "crop.classifier_disagreement"
    assert result.decision.action == ACTION_EXPERT
    assert result.relay.pump_on is False
    assert result.advisory["chemical_advice_allowed"] is False
