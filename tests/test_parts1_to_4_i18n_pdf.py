"""Comprehensive tests for Part 1 (Cited Dose & Gate), Part 2 (IST Spray Windows), Part 3 (i18n & AST Lint), and Part 4 (1-Page PDF)."""

from __future__ import annotations

import ast
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pymupdf

from src.advisory.lookup import (
    ADVISORY_DISCLAIMER,
    DOSE_UNAVAILABLE_MSG,
    load_advisory_table,
    lookup_advisory,
)
from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    ACTION_INTERVENE,
    ACTION_MONITOR,
)
from src.i18n.catalog import SUPPORTED_LANGS, load_catalog, t
from src.inference.pipeline import SprayerPipeline
from src.reporting.pdf_export import generate_diagnostic_pdf_bytes
from src.weather.client import evaluate_weather_rules
from src.weather.spray_window import IST, find_spray_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "configs" / "advisory.csv"
WX_YAML = REPO_ROOT / "configs" / "weather_rules.yaml"


# ----------------------------------------------------------------------
# PART 1: Advisory CSV Verification, Strict Chemical Gate & Quantity Math
# ----------------------------------------------------------------------


def test_advisory_verified_rows_and_quantity_arithmetic() -> None:
    table = load_advisory_table(CSV_PATH)
    assert len(table) == 14

    for cls_id, row in table.items():
        if row["status"] == "VERIFIED_ROW":
            url = row["source_url"]
            parsed = urlparse(url)
            assert parsed.scheme in ("http", "https")
            assert len(parsed.path.strip("/")) > 2, f"Homepage URL disallowed for {cls_id}: {url}"
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["last_verified_date"]), cls_id

    # Independent arithmetic check for Early blight (Mancozeb 75% WG, 2.0 g/L, 202 L/acre)
    adv_eb = lookup_advisory(
        "Tomato___Early_blight",
        abstained=False,
        csv_path=CSV_PATH,
        quality_passed=True,
        crop_supported=True,
        action=ACTION_INTERVENE,
        tank_litres=15.0,
        area_value=1.5,
        area_unit="acre",
    )
    assert adv_eb["chemical_advice_allowed"] is True
    assert adv_eb["disclaimer"] == ADVISORY_DISCLAIMER
    q = adv_eb["quantity"]
    assert q["available"] is True
    assert q["tank_product_min"] == round(2.0 * 15.0, 2)
    assert q["area_product_min"] == round(2.0 * (202.0 * 1.5), 2)

    # Independent arithmetic check for Septoria range dose (0.4-0.5 mL/L)
    adv_sep = lookup_advisory(
        "Tomato___Septoria_leaf_spot",
        abstained=False,
        csv_path=CSV_PATH,
        quality_passed=True,
        crop_supported=True,
        action=ACTION_INTERVENE,
        tank_litres=20.0,
    )
    assert adv_sep["quantity"]["tank_product_min"] == round(0.4 * 20.0, 2)
    assert adv_sep["quantity"]["tank_product_max"] == round(0.5 * 20.0, 2)


def test_disease_type_safety_and_strict_gates() -> None:
    # Viral classes -> NO fungicide & NO chemical cure
    for v_cls in ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus"):
        adv = lookup_advisory(v_cls, abstained=False, csv_path=CSV_PATH, action=ACTION_INTERVENE, tank_litres=15.0)
        assert adv["disease_type"] == "viral"
        assert adv["chemical_advice_allowed"] is False
        assert adv["quantity"]["available"] is False
        assert "fungicide" not in str(adv["guidance"].get("active_ingredient", "")).lower()

    # Mite class -> Acaricide (IRAC 21A), word "fungicide" never suggested
    adv_mite = lookup_advisory(
        "Tomato___Spider_mites Two-spotted_spider_mite",
        abstained=False,
        csv_path=CSV_PATH,
        action=ACTION_INTERVENE,
        tank_litres=15.0,
    )
    assert adv_mite["disease_type"] == "mite"
    assert adv_mite["chemical_advice_allowed"] is True
    assert "IRAC 21A" in adv_mite["guidance"]["frac_irac_group"]
    combined_mite_txt = " ".join(
        str(adv_mite["guidance"].get(k, ""))
        for k in ("active_ingredient", "rotation_note", "non_chemical_options", "source_title")
    ).lower()
    assert "fungicide" not in combined_mite_txt

    # Bacterial spot -> UNVERIFIED + notes that fungicides alone do not control bacteria
    adv_bac = lookup_advisory("Tomato___Bacterial_spot", abstained=False, csv_path=CSV_PATH, action=ACTION_INTERVENE)
    assert adv_bac["disease_type"] == "bacterial"
    assert adv_bac["advisory_status"] == "UNVERIFIED_CONSULT_AGRONOMIST"
    assert adv_bac["chemical_advice_allowed"] is False
    assert adv_bac["quantity"]["message"] == DOSE_UNAVAILABLE_MSG
    assert "fungicides alone do not control bacteria" in adv_bac["guidance"]["active_ingredient"].lower()

    # Delay / Monitor / Abstain / QualityFail / CropReject / Healthy -> chemical advice strictly withheld
    for non_int_act in (ACTION_DELAY, ACTION_MONITOR, ACTION_EXPERT):
        adv_blocked = lookup_advisory("Tomato___Early_blight", abstained=False, csv_path=CSV_PATH, action=non_int_act)
        assert adv_blocked["chemical_advice_allowed"] is False
        assert adv_blocked["quantity"]["available"] is False

    adv_q = lookup_advisory("Tomato___Early_blight", abstained=False, csv_path=CSV_PATH, quality_passed=False, action=ACTION_INTERVENE)
    assert adv_q["chemical_advice_allowed"] is False
    adv_c = lookup_advisory("Tomato___Early_blight", abstained=False, csv_path=CSV_PATH, crop_supported=False, action=ACTION_INTERVENE)
    assert adv_c["chemical_advice_allowed"] is False
    adv_h = lookup_advisory("Tomato___healthy", abstained=False, csv_path=CSV_PATH, action=ACTION_MONITOR)
    assert adv_h["chemical_advice_allowed"] is False


# ----------------------------------------------------------------------
# PART 2: 48h IST Spray Timing Schedule
# ----------------------------------------------------------------------


def _make_48h_hourly(start: datetime, **overrides: list[float]) -> dict[str, list]:
    base = {
        "time": [(start + timedelta(hours=i)).isoformat() for i in range(48)],
        "temperature_2m": [23.0] * 48,
        "relative_humidity_2m": [65.0] * 48,
        "wind_speed_10m": [5.0] * 48,
        "precipitation_probability": [5.0] * 48,
        "rain": [0.0] * 48,
    }
    base.update(overrides)
    return base


def test_spray_window_rain_wind_bees_and_missing_weather() -> None:
    anchor = datetime(2026, 12, 10, 0, 0, tzinfo=IST)

    # Clear day -> finds up to 2 windows inside 05-09 / 16-19 IST, skipping 09-16 bee hours
    res_ok = find_spray_windows(_make_48h_hourly(anchor), WX_YAML, weather_source="open-meteo", now_ist=anchor)
    assert res_ok.status == "windows_found"
    assert 1 <= len(res_ok.windows) <= 2
    for w in res_ok.windows:
        hr = datetime.fromisoformat(w.start_iso).astimezone(IST).hour
        assert hr not in range(9, 16)

    # Rain within rainfastness window (e.g. rain spike right after morning hours)
    rain_arr = [0.0] * 48
    prob_arr = [5.0] * 48
    for idx in range(48):
        rain_arr[idx] = 2.0
        prob_arr[idx] = 90.0
    res_rain = find_spray_windows(
        _make_48h_hourly(anchor, rain=rain_arr, precipitation_probability=prob_arr),
        WX_YAML,
        weather_source="open-meteo",
        now_ist=anchor,
    )
    assert res_rain.status == "no_window"
    assert res_rain.windows == []
    assert res_rain.summary_key == "wx.win_none_48h"

    # High wind -> not suitable
    res_wind = find_spray_windows(
        _make_48h_hourly(anchor, wind_speed_10m=[20.0] * 48),
        WX_YAML,
        weather_source="open-meteo",
        now_ist=anchor,
    )
    assert res_wind.status == "no_window"
    assert res_wind.windows == []

    # Missing weather -> unavailable + manual check rules
    ctx_missing = evaluate_weather_rules(None, WX_YAML)
    assert ctx_missing.status == "unknown"
    assert ctx_missing.spray_schedule is not None
    assert ctx_missing.spray_schedule.status == "unavailable"
    assert ctx_missing.spray_schedule.windows == []
    assert len(ctx_missing.spray_schedule.manual_rules_keys) >= 4


# ----------------------------------------------------------------------
# PART 3: i18n Parity, English Fallback Logging, and Zero Literal st.* AST Check
# ----------------------------------------------------------------------


def test_i18n_catalog_parity_placeholders_and_fallback_logging(caplog) -> None:
    en = load_catalog("en")
    hi = load_catalog("hi")
    assert len(en) > 100
    assert set(en.keys()) == set(hi.keys())

    ph_re = re.compile(r"\{([a-zA-Z0-9_]+)\}")
    for key in en:
        assert set(ph_re.findall(en[key])) == set(ph_re.findall(hi[key])), f"Placeholder mismatch hi: {key}"

    with caplog.at_level(logging.WARNING, logger="cropshield.i18n"):
        fallback = t("test_missing_only_fallback_key", "hi")
    assert fallback == "test_missing_only_fallback_key"
    assert any("test_missing_only_fallback_key" in rec.message for rec in caplog.records)


def test_ast_no_hardcoded_user_strings_in_streamlit_calls() -> None:
    app_files = sorted((REPO_ROOT / "app").rglob("*.py"))
    assert app_files

    technical_kwargs = {
        "key",
        "type",
        "layout",
        "initial_sidebar_state",
        "page_icon",
        "icon",
        "url_path",
        "position",
        "mime",
        "format",
        "gap",
        "width",
        "height",
        "border",
        "horizontal",
        "unsafe_allow_html",
        "use_container_width",
        "hide_index",
        "vertical_alignment",
        "label_visibility",
    }

    offenses: list[str] = []
    for path in app_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "st"):
                continue
            fn_name = func.attr
            if fn_name in ("session_state", "query_params", "cache_resource"):
                continue

            # Check positional arguments
            for idx, arg in enumerate(node.args):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
                    offenses.append(f"{path.name}:{node.lineno} st.{fn_name} pos[{idx}]={arg.value!r}")
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    for elt in arg.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.strip():
                            offenses.append(f"{path.name}:{node.lineno} st.{fn_name} list_elt={elt.value!r}")

            # Check user-visible keyword arguments
            for kw in node.keywords:
                if kw.arg is None or kw.arg in technical_kwargs:
                    continue
                if kw.arg in ("value",) and fn_name == "text_input" and str(getattr(kw.value, "value", "")) in ("", "COM3"):
                    continue
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value, str) and kw.value.strip():
                    offenses.append(f"{path.name}:{node.lineno} st.{fn_name} kw {kw.arg}={kw.value.value!r}")

    assert not offenses, f"Hardcoded user-visible strings found in st.* calls: {offenses}"


# ----------------------------------------------------------------------
# PART 4: Single-Page PDF Verification Across All Languages & Scenarios
# ----------------------------------------------------------------------


_ALLOWED_ASCII_WHITELIST = {
    "cropshield",
    "tomato",
    "grape",
    "onion",
    "apple",
    "scab",
    "early",
    "blight",
    "late",
    "septoria",
    "leaf",
    "spot",
    "mold",
    "spider",
    "mites",
    "two",
    "spotted",
    "mite",
    "target",
    "yellow",
    "curl",
    "virus",
    "mosaic",
    "healthy",
    "black",
    "rot",
    "esca",
    "measles",
    "isariopsis",
    "bacterial",
    "mancozeb",
    "wg",
    "azoxystrobin",
    "sc",
    "fluxapyroxad",
    "pyraclostrobin",
    "fenazaquin",
    "ec",
    "trichoderma",
    "asperellum",
    "solanum",
    "bemisia",
    "tabaci",
    "tmv",
    "tomv",
    "frac",
    "irac",
    "m03",
    "m01",
    "21a",
    "4a",
    "g",
    "ml",
    "l",
    "km",
    "h",
    "c",
    "rh",
    "tsp",
    "ist",
    "hsv",
    "ood",
    "ppe",
    "phi",
    "onnx",
    "kvk",
    "etl",
    "ipm",
    "idm",
    "mrl",
    "eu",
    "rgb",
    "ppqs",
    "cib",
    "rc",
    "tnau",
    "icar",
    "nrc",
    "nrcg",
    "grapes",
    "annexure",
    "grabcut",
    "pune",
    "plot",
    "https",
    "ppqs",
    "gov",
    "in",
    "sites",
    "default",
    "files",
    "fungicide",
    "mup",
    "as",
    "on",
    "pdf",
    "agritech",
    "ac",
    "crop",
    "protection",
    "diseases",
    "html",
    "nrcgrapes",
    "htm",
    "divisions",
    "major",
    "uses",
    "of",
    "pesticides",
    "insecticide",
}


def test_one_page_pdf_all_scenarios_and_languages_clean() -> None:
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    now = datetime.now(IST).replace(minute=0, second=0, microsecond=0)
    hourly_ok = _make_48h_hourly(now)
    wx_good = {
        "source": "open-meteo",
        "temperature_c": 24.0,
        "relative_humidity_pct": 65.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": 10.0,
        "forecast_total_rain_mm": 0.0,
        "hourly": hourly_ok,
    }
    wx_rain = {
        "source": "open-meteo",
        "temperature_c": 24.0,
        "relative_humidity_pct": 85.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 2.0,
        "forecast_max_rain_prob_pct": 90.0,
        "forecast_total_rain_mm": 6.0,
        "hourly": _make_48h_hourly(now, rain=[2.0] * 48, precipitation_probability=[90.0] * 48),
    }

    pdir = REPO_ROOT / "app" / "assets" / "demo_presets"
    scenarios = {
        "healthy": pipe.run_bytes((pdir / "02_healthy_grape.jpg").read_bytes(), weather_data=wx_good, field_mode=False, use_field_adapter=False),
        "disease_spray": pipe.run_bytes(
            (pdir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes(),
            weather_data=wx_good,
            field_mode=False,
            use_field_adapter=False,
            tank_litres=15.0,
            area_value=1.0,
            area_unit="acre",
        ),
        "disease_delay": pipe.run_bytes(
            (pdir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes(),
            weather_data=wx_rain,
            field_mode=False,
            use_field_adapter=False,
        ),
        "abstention": pipe.run_bytes((pdir / "03_blurry_tomato_leaf.jpg").read_bytes(), weather_data=wx_good),
        "unsupported_crop": pipe.run_bytes((pdir / "07_real_onion_field_ood.jpg").read_bytes(), weather_data=wx_good),
    }

    assert scenarios["disease_spray"].decision.action == ACTION_INTERVENE
    assert scenarios["disease_spray"].relay.pump_on is True
    assert scenarios["disease_delay"].decision.action == ACTION_DELAY
    assert scenarios["disease_delay"].relay.pump_on is False
    assert scenarios["healthy"].relay.pump_on is False
    assert scenarios["abstention"].relay.pump_on is False
    assert scenarios["unsupported_crop"].relay.pump_on is False

    for sc_name, res in scenarios.items():
        for lang in SUPPORTED_LANGS:
            pdf_bytes = generate_diagnostic_pdf_bytes(res, location_label="Pune Plot", lang=lang)
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            assert len(doc) == 1, f"{sc_name}/{lang} exceeded 1 page: {len(doc)}"

            txt = doc[0].get_text("text")
            assert "\ufffd" not in txt, f"Missing glyph tofu box detected in {sc_name}/{lang}"
            assert t("pdf.sec_result", lang) in txt
            assert t("pdf.sec_action", lang) in txt
            assert t("legal.disclaimer", lang)[:30] in txt

            # Render PNG pixel sanity check (non-empty rendering)
            pix = doc[0].get_pixmap(dpi=100)
            arr = np.frombuffer(pix.samples, dtype=np.uint8)
            assert float(np.std(arr)) > 10.0

            # Non-intervention scenarios MUST NOT include pesticide dose or tank quantity
            if sc_name != "disease_spray":
                assert "Mancozeb" not in txt
                assert t("pdf.dose_per_l", lang) not in txt
                assert t("pdf.qty_tank", lang, tank=15.0) not in txt
                assert "404.0" not in txt
            else:
                assert "Mancozeb 75% WG" in txt
                assert t("pdf.dose_per_l", lang) in txt
                assert "30.0" in txt

            # Check no unexpected English body prose leaks into Hindi PDFs
            if lang == "hi":
                txt_no_urls = re.sub(r"https?://\S+", " ", txt)
                ascii_words = {
                    w.lower()
                    for w in re.findall(r"[A-Za-z]+", txt_no_urls)
                    if len(w) > 1
                }
                unrecognized = sorted(ascii_words - _ALLOWED_ASCII_WHITELIST)
                assert not unrecognized, f"Untranslated English tokens in {sc_name}/{lang} PDF: {unrecognized}"
