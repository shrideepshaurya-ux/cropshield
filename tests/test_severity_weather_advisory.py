"""Unit tests for Step 7 severity, Step 8 weather, and Step 9 advisory & dose helper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.advisory.lookup import compute_label_dose_mix, lookup_advisory
from src.severity.leaf_area import AFFECTED_AREA_DISCLAIMER, estimate_affected_leaf_area
from src.weather.client import evaluate_weather_rules

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hsv_affected_area_detects_lesion_on_green_leaf() -> None:
    # Build synthetic green leaf (RGB ~ 30, 160, 40) on white background, then add brown lesion
    healthy_leaf = np.full((120, 120, 3), 255, dtype=np.uint8)
    healthy_leaf[20:100, 20:100] = [30, 160, 40]
    res_healthy = estimate_affected_leaf_area(healthy_leaf)
    assert res_healthy.affected_area_pct < 1.0
    assert res_healthy.disclaimer == AFFECTED_AREA_DISCLAIMER

    diseased_leaf = healthy_leaf.copy()
    diseased_leaf[40:70, 40:70] = [135, 85, 25]  # Brown necrotic patch
    res_diseased = estimate_affected_leaf_area(diseased_leaf)
    assert res_diseased.affected_area_pct > 10.0
    assert res_diseased.overlay_rgb.shape == diseased_leaf.shape


def test_weather_rules_favorable_rain_wind_and_unknown() -> None:
    cfg = REPO_ROOT / "configs" / "weather_rules.yaml"

    fav = evaluate_weather_rules(
        {
            "source": "manual",
            "temperature_c": 24.0,
            "relative_humidity_pct": 65.0,
            "wind_speed_kmh": 5.5,
            "current_rain_mm": 0.0,
            "forecast_max_rain_prob_pct": 10.0,
            "forecast_total_rain_mm": 0.0,
        },
        cfg,
    )
    assert fav.status == "favorable"
    assert fav.delay_recommended is False
    assert len(fav.citations) >= 1

    rainy = evaluate_weather_rules(
        {
            "source": "manual",
            "temperature_c": 24.0,
            "relative_humidity_pct": 75.0,
            "wind_speed_kmh": 5.0,
            "current_rain_mm": 0.0,
            "forecast_max_rain_prob_pct": 80.0,
            "forecast_total_rain_mm": 3.5,
        },
        cfg,
    )
    assert rainy.status == "unfavorable"
    assert rainy.delay_recommended is True

    windy = evaluate_weather_rules(
        {
            "source": "manual",
            "temperature_c": 24.0,
            "relative_humidity_pct": 60.0,
            "wind_speed_kmh": 22.0,
            "current_rain_mm": 0.0,
            "forecast_max_rain_prob_pct": 0.0,
            "forecast_total_rain_mm": 0.0,
        },
        cfg,
    )
    assert windy.status == "unfavorable"
    assert windy.delay_recommended is True

    unk = evaluate_weather_rules(None, cfg)
    assert unk.status == "unknown"
    assert unk.delay_recommended is True


def test_advisory_lookup_and_dose_arithmetic_helper() -> None:
    csv_path = REPO_ROOT / "configs" / "advisory.csv"

    verified = lookup_advisory("Tomato___Early_blight", abstained=False, csv_path=csv_path, action="Consider intervention")
    assert verified["advisory_status"] == "VERIFIED_ROW"
    assert len(verified["mandatory_safety_reminders"]) == 5
    assert "TNAU" in verified["guidance"]["source_name"]

    unverified = lookup_advisory("Tomato___Target_Spot", abstained=False, csv_path=csv_path)
    assert unverified["advisory_status"] == "UNVERIFIED_CONSULT_AGRONOMIST"
    assert "Consult an agronomist" in unverified["message"]

    withheld = lookup_advisory("Tomato___Early_blight", abstained=True, csv_path=csv_path)
    assert withheld["advisory_status"] == "WITHHELD_ABSTAINED"
    assert withheld["guidance"] is None

    mix = compute_label_dose_mix(label_rate_per_liter=2.5, tank_volume_liters=15.0)
    assert mix["tank_total_product"] == 37.5

    with pytest.raises(ValueError):
        compute_label_dose_mix(label_rate_per_liter=0.0, tank_volume_liters=15.0)

def test_partial_rain_data_never_allows_intervention() -> None:
    cfg = REPO_ROOT / "configs" / "weather_rules.yaml"
    good = {
        "temperature_c": 24, "relative_humidity_pct": 65, "wind_speed_kmh": 5.5,
        "current_rain_mm": 0, "forecast_max_rain_prob_pct": 10, "forecast_total_rain_mm": 0,
    }
    assert evaluate_weather_rules(good, cfg).status == "favorable"
    for field in ("current_rain_mm", "forecast_max_rain_prob_pct", "forecast_total_rain_mm"):
        for invalid in (None, float("nan"), float("inf"), -1):
            assert evaluate_weather_rules({**good, field: invalid}, cfg).status == "unknown"


def test_forecast_requires_contiguous_precipitation_readings() -> None:
    from src.weather.client import _rain_lookahead

    hourly = {"time": ["2026-12-11T18:00", "2026-12-11T19:00", "2026-12-11T20:00", "2026-12-11T21:00"],
              "precipitation_probability": [99, 10, 15, 20], "rain": [6, 0, 0.1, 0.2]}
    assert _rain_lookahead("2026-12-11T18:15", hourly, 2) == ([10, 15, 20], [0, 0.1, 0.2])
    assert _rain_lookahead("2026-12-11T18:15", hourly, 3) == ([], [])
    assert _rain_lookahead("2026-12-11T18:15", {**hourly, "rain": [6, None, 0, 0.2]}, 2) == ([], [])


def test_advisory_without_an_intervention_action_shows_no_quantity() -> None:
    result = lookup_advisory(
        "Tomato___Early_blight", abstained=False, csv_path=REPO_ROOT / "configs" / "advisory.csv",
    )
    assert result["chemical_advice_allowed"] is False
    assert result["quantity"]["available"] is False
