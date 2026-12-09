"""Unit tests for Task 1 (Crop Gate), Task 2 (Adapter Shortcut & Grouped Split), & Task 3 (Onion OOD)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.crop_gate.identify import CropGateClassifier, CropResult
from src.inference.pipeline import SprayerPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]

GOOD_WX = {
    "source": "manual",
    "temperature_c": 24.0,
    "relative_humidity_pct": 65.0,
    "wind_speed_kmh": 5.5,
    "current_rain_mm": 0.0,
    "forecast_max_rain_prob_pct": 10.0,
    "forecast_total_rain_mm": 0.0,
}


def test_bare_soil_blocked_with_relay_off() -> None:
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    # Construct pure dry brown clay soil image (no chlorophyll foliage)
    soil = np.full((240, 240, 3), [122, 92, 70], dtype=np.uint8)
    rng = np.random.default_rng(1)
    soil = np.clip(soil.astype(np.int16) + rng.integers(-22, 23, size=soil.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(soil, mode="RGB").save(buf, format="JPEG", quality=92)
    res = pipe.run_bytes(buf.getvalue(), filename="bare_soil_test.jpg", weather_data=GOOD_WX)
    assert res.quality.passed is True
    assert res.crop_result is not None
    assert res.crop_result.supported is False
    assert res.crop_result.name == "bare_soil"
    assert res.top_predictions == []
    assert res.relay is not None and res.relay.pump_on is False
    assert res.advisory["advisory_status"] == "WITHHELD_ABSTAINED"


def test_real_onion_ood_preset_rejected_with_no_spray() -> None:
    onion_preset = REPO_ROOT / "app" / "assets" / "demo_presets" / "07_real_onion_field_ood.jpg"
    if not onion_preset.is_file():
        return
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    res = pipe.run_bytes(onion_preset.read_bytes(), filename="onion_01.jpg", weather_data=GOOD_WX)
    assert res.quality.passed is True
    assert res.reliability.get("abstain") is True
    assert res.relay is not None and res.relay.pump_on is False
    assert res.decision is not None and res.decision.pump_allowed is False
    assert res.advisory["advisory_status"] == "WITHHELD_ABSTAINED"


def test_grouped_split_and_ui_assets_keep_zero_fit_overlap() -> None:
    grouped_path = REPO_ROOT / "data" / "field_collection" / "field_grouped_split.json"
    if not grouped_path.is_file():
        return
    data = json.loads(grouped_path.read_text(encoding="utf-8"))
    adapt = set(data["splits"]["field_adapt"])
    ftest = set(data["splits"]["field_test"])
    assert len(adapt & ftest) == 0
    # img109 & img110 had near-identical dhash<=12 and must remain together
    if "img109.jpeg" in adapt or "img109.jpeg" in ftest:
        assert ("img109.jpeg" in adapt) == ("img110.jpeg" in adapt)
    # UI Zone Map assets must strictly come from held-out field_test (never adapt)
    plot_dir = REPO_ROOT / "app" / "assets" / "real_field_plot"
    if plot_dir.is_dir():
        plot_names = {p.name.split("_", 1)[1] for p in plot_dir.glob("*.jpeg") if "_" in p.name}
        assert len(plot_names) > 0
        assert len(plot_names & adapt) == 0


def test_audit_json_reports_zero_soil_fit_overlap() -> None:
    audit_path = REPO_ROOT / "models" / "metadata" / "field_adapter_audit_after.json"
    if audit_path.is_file():
        aud = json.loads(audit_path.read_text(encoding="utf-8"))
        soil_meta = aud.get("soil_leakage_audit", {})
        if soil_meta:
            assert soil_meta["fit_eval_filename_overlap_count"] == 0
        # Verify onion_13 failure honesty metadata is captured when onion set ran
        d_on = aud.get("Config_D_full_debiased_Adapter_Plus_CropGate", {}).get("onion_15_ood", {})
        if d_on.get("samples"):
            assert any(s["file"] == "onion_13.jpg" and s["accepted_pred"] == "Tomato___healthy" for s in d_on["samples"])


def test_crop_gate_metadata_loaded() -> None:
    gate = CropGateClassifier(REPO_ROOT / "models" / "metadata", "resnet18")
    if (REPO_ROOT / "models" / "metadata" / "crop_gate_resnet18.npz").is_file():
        assert gate.is_ready is True
        assert set(["tomato", "grape"]).issubset(set(gate.classes))
