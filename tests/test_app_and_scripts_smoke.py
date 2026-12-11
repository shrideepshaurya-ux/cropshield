"""Smoke tests for syntax compilation, demo presets, and CropShield UI modules."""

from __future__ import annotations

import importlib
import py_compile
import sys
from pathlib import Path

from src.inference.pipeline import SprayerPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_all_python_modules_compile_cleanly() -> None:
    for folder in ("app", "src", "scripts"):
        for py_file in (REPO_ROOT / folder).rglob("*.py"):
            py_compile.compile(str(py_file), doraise=True)


def test_pipeline_runs_all_demo_presets_gracefully() -> None:
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    preset_dir = REPO_ROOT / "app" / "assets" / "demo_presets"

    clear_bytes = (preset_dir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes()
    res_clear = pipe.run_bytes(clear_bytes, filename="01_clear.jpg")
    assert res_clear.quality.passed is True
    assert res_clear.severity is not None
    assert res_clear.relay.pump_on is False

    blur_bytes = (preset_dir / "03_blurry_tomato_leaf.jpg").read_bytes()
    res_blur = pipe.run_bytes(blur_bytes, filename="03_blur.jpg")
    assert res_blur.quality.passed is False
    assert res_blur.relay.pump_on is False


def test_cropshield_pages_assets_and_presets_load() -> None:
    ui_helpers = importlib.import_module("app.components.ui_helpers")
    i18n = importlib.import_module("app.components.i18n")
    overview = importlib.import_module("app.views.overview")
    diagnostics = importlib.import_module("app.views.diagnostics")
    field_zones = importlib.import_module("app.views.field_zones")
    advisory_safety = importlib.import_module("app.views.advisory_safety")
    ask_cropshield = importlib.import_module("app.views.ask_cropshield")
    chat_panel = importlib.import_module("app.components.chat_panel")
    research_tab = importlib.import_module("app.views.research_tab")
    dashboard = importlib.import_module("app.dashboard")

    assert hasattr(dashboard, "main")
    assert hasattr(overview, "render_overview")
    assert hasattr(diagnostics, "render_diagnostics")
    assert hasattr(field_zones, "render_field_zones")
    assert hasattr(advisory_safety, "render_advisory_safety")
    assert hasattr(ask_cropshield, "render_ask_cropshield")
    assert hasattr(chat_panel, "render_chat_panel")
    assert hasattr(research_tab, "render_research_tab")
    assert set(i18n.TRANSLATIONS.keys()) == {"EN", "HI"}
    assert "Not validated in the field" in ui_helpers.HONEST_STATEMENT

    assets_dir = REPO_ROOT / "app" / "assets"
    assert "<svg" in (assets_dir / "cropshield_logo.svg").read_text(encoding="utf-8")
    assert "<svg" in (assets_dir / "cropshield_mark.svg").read_text(encoding="utf-8")
    assert ".cs-card-3d" in (assets_dir / "styles.css").read_text(encoding="utf-8")

    preset_dir = assets_dir / "demo_presets"
    for filename in ui_helpers.PRESET_LABELS:
        raw = ui_helpers.load_preset_bytes(preset_dir, filename)
        assert len(raw) > 100


def test_all_streamlit_views_render_without_exceptions() -> None:
    """Render every multi-page CropShield view via AppTest (catching signature/import bugs)."""
    from streamlit.testing.v1 import AppTest

    root_str = repr(str(REPO_ROOT))
    views = [
        ("render_overview", "app.views.overview"),
        ("render_diagnostics", "app.views.diagnostics"),
        ("render_field_zones", "app.views.field_zones"),
        ("render_advisory_safety", "app.views.advisory_safety"),
        ("render_ask_cropshield", "app.views.ask_cropshield"),
        ("render_voice_assistant", "app.views.voice_assistant"),
        ("render_research_tab", "app.views.research_tab"),
    ]
    for lang in ("en", "hi"):
        for fn, mod in views:
            code = "\n".join(
                [
                    "import sys",
                    f"sys.path.insert(0, {root_str})",
                    "import streamlit as st",
                    f"st.session_state['ui_lang'] = {lang!r}",
                    f"from {mod} import {fn}",
                    f"{fn}()",
                ]
            )
            at = AppTest.from_string(code, default_timeout=45)
            at.run()
            assert len(at.exception) == 0, f"{fn} ({lang}): {[e.value for e in at.exception]}"

def test_diagnostics_controls_clear_the_previous_scan_on_empty_upload() -> None:
    from streamlit.testing.v1 import AppTest

    path = repr(str(REPO_ROOT))
    code = "\n".join((
        "import sys",
        f"sys.path.insert(0, {path})",
        "from app.views.diagnostics import render_diagnostics",
        "render_diagnostics()",
    ))
    at = AppTest.from_string(code, default_timeout=45).run()
    assert not at.exception
    assert at.session_state["last_result"] is not None
    at.selectbox(key="diag_preset_select").set_value("03_blurry_tomato_leaf.jpg").run()
    assert not at.exception
    assert not at.session_state["last_result"].quality.passed
    assert not at.session_state["last_result"].relay.pump_on
    at.radio(key="diag_input_mode_radio").set_value("upload").run()
    assert not at.exception
    assert "last_result" not in at.session_state
    assert at.checkbox(key="diag_adapter_upload").value is False
    assert at.radio(key="diag_wx_mode_upload").value == "missing"


def test_manual_weather_form_applies_all_values_and_withholds_invalid_readings() -> None:
    from streamlit.testing.v1 import AppTest

    path = repr(str(REPO_ROOT))
    code = "\n".join((
        "import sys",
        f"sys.path.insert(0, {path})",
        "from app.views.diagnostics import render_diagnostics",
        "render_diagnostics()",
    ))
    at = AppTest.from_string(code, default_timeout=45).run()
    at.radio(key="diag_input_mode_radio").set_value("upload").run()
    at.radio(key="diag_wx_mode_upload").set_value("manual").run()
    raw = {
        "temperature_c": "24.5",
        "relative_humidity_pct": "65",
        "wind_speed_kmh": "5,5",
        "current_rain_mm": "0",
        "forecast_max_rain_prob_pct": "10",
        "forecast_total_rain_mm": "0",
    }
    for key, value in raw.items():
        field = at.text_input(key=f"diag_manual_{key}_upload")
        assert field.value == ""
        field.set_value(value)
    submit = "FormSubmitter:diag_manual_weather_upload-Apply weather readings"
    at.button(key=submit).click().run()
    assert not at.exception
    assert at.session_state["diag_applied_weather_upload"] == {
        "source": "manual",
        **{key: float(value.replace(",", ".")) for key, value in raw.items()},
    }
    at.text_input(key="diag_manual_forecast_max_rain_prob_pct_upload").set_value("101")
    at.button(key=submit).click().run()
    assert not at.exception
    assert at.session_state["diag_applied_weather_upload"] is None
    assert any("Weather remains unknown" in notice.value for notice in at.warning)
