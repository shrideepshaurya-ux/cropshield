"""Unit tests for CropShield A+ upgrades: Grad-CAM, Split Conformal, Field Mode, PDF & i18n."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from app.components.i18n import TRANSLATIONS, tr
from src.advisory.lookup import lookup_advisory
from src.calibration.conformal import evaluate_conformal_sets, fit_split_conformal, predict_conformal_set
from src.inference.pipeline import SprayerPipeline
from src.reporting.pdf_export import generate_diagnostic_pdf_bytes
from src.severity.field_preprocess import build_tta_views, isolate_leaf_foreground

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_split_conformal_coverage_and_prediction_set() -> None:
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 4, size=400)
    probs = rng.dirichlet(np.ones(4) * 0.25, size=400)
    for i, y in enumerate(labels):
        probs[i, y] += 3.5
    probs = probs / probs.sum(axis=1, keepdims=True)

    fit = fit_split_conformal(probs[:200], labels[:200], alpha=0.05)
    ev = evaluate_conformal_sets(probs[200:], labels[200:], fit["prob_cutoff"])
    assert ev["empirical_coverage"] >= 0.90

    c_set = predict_conformal_set(np.array([0.85, 0.10, 0.03, 0.02]), ["a", "b", "c", "d"], 0.15)
    assert c_set["set_size"] >= 1
    assert c_set["classes"][0]["class_name"] == "a"


def test_field_leaf_isolation_and_tta_views() -> None:
    # Green leaf centered on brown soil clutter
    scene = np.full((140, 140, 3), [110, 75, 50], dtype=np.uint8)
    scene[35:105, 35:105] = [30, 165, 45]
    iso, mask, info = isolate_leaf_foreground(scene, crop_to_leaf=True)
    assert mask.ndim == 2
    assert info["applied"] is True
    assert iso.shape[0] <= scene.shape[0]
    views = build_tta_views(iso)
    assert len(views) == 4


def test_pipeline_cam_pdf_and_expanded_advisory() -> None:
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    preset = (REPO_ROOT / "app" / "assets" / "demo_presets" / "01_clear_diseased_tomato_early_blight.jpg").read_bytes()
    out = pipe.run_bytes(
        preset,
        filename="01_clear.jpg",
        weather_data={
            "source": "manual",
            "temperature_c": 24.0,
            "relative_humidity_pct": 65.0,
            "wind_speed_kmh": 5.5,
            "current_rain_mm": 0.0,
            "forecast_max_rain_prob_pct": 10.0,
            "forecast_total_rain_mm": 0.0,
        },
        field_mode=True,
    )
    assert out.cam_overlay_rgb is not None
    assert out.cam_meta.get("feature_shape", [0])[0] == 512
    assert out.conformal.get("set_size", 0) >= 1

    pdf = generate_diagnostic_pdf_bytes(out, filename="01_clear.jpg", sector_id="A3")
    assert pdf.startswith(b"%PDF-") and len(pdf) > 5000

    csv_path = REPO_ROOT / "configs" / "advisory.csv"
    assert lookup_advisory("Tomato___Septoria_leaf_spot", abstained=False, csv_path=csv_path)["advisory_status"] == "VERIFIED_ROW"
    assert lookup_advisory("Tomato___Target_Spot", abstained=False, csv_path=csv_path)["advisory_status"] == "UNVERIFIED_CONSULT_AGRONOMIST"


def test_multilingual_translations_complete() -> None:
    for code in ("EN", "MR", "HI"):
        assert code in TRANSLATIONS
        assert len(tr("diag_title", code)) > 3
        assert len(tr("actions", code)) == 4


def test_field_adapter_toggle_improves_unseen_indian_seedling() -> None:
    sample_path = REPO_ROOT / "data" / "field_collection" / "raw" / "dataset" / "img14.jpeg"
    if not sample_path.is_file():
        return
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    if not pipe.predictor.has_field_adapter:
        return
    raw_bytes = sample_path.read_bytes()
    wx = {
        "source": "manual",
        "temperature_c": 24.0,
        "relative_humidity_pct": 65.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": 10.0,
        "forecast_total_rain_mm": 0.0,
    }
    res_off = pipe.run_bytes(raw_bytes, filename="img14.jpeg", weather_data=wx, use_field_adapter=False)
    res_on = pipe.run_bytes(raw_bytes, filename="img14.jpeg", weather_data=wx, use_field_adapter=True)
    assert res_off.field_adapter_info["applied"] is False
    assert res_on.field_adapter_info["applied"] is True
    assert res_on.top_predictions[0]["class_name"] == "Tomato___healthy"
    assert res_on.reliability["reliable"] is True
    assert res_on.severity is not None and res_on.severity.affected_area_pct < 12.0
