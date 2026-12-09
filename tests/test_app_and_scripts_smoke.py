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
    overview = importlib.import_module("app.pages.overview")
    diagnostics = importlib.import_module("app.pages.diagnostics")
    field_zones = importlib.import_module("app.pages.field_zones")
    advisory_safety = importlib.import_module("app.pages.advisory_safety")
    research_tab = importlib.import_module("app.pages.research_tab")
    dashboard = importlib.import_module("app.dashboard")

    assert hasattr(dashboard, "main")
    assert hasattr(overview, "render_overview")
    assert hasattr(diagnostics, "render_diagnostics")
    assert hasattr(field_zones, "render_field_zones")
    assert hasattr(advisory_safety, "render_advisory_safety")
    assert hasattr(research_tab, "render_research_tab")
    assert "EN" in i18n.TRANSLATIONS
    assert "Not validated in the field" in ui_helpers.HONEST_STATEMENT

    assets_dir = REPO_ROOT / "app" / "assets"
    assert "<svg" in (assets_dir / "cropshield_logo.svg").read_text(encoding="utf-8")
    assert "<svg" in (assets_dir / "cropshield_mark.svg").read_text(encoding="utf-8")
    assert ".cs-card-3d" in (assets_dir / "styles.css").read_text(encoding="utf-8")

    preset_dir = assets_dir / "demo_presets"
    for filename in ui_helpers.PRESET_LABELS:
        raw = ui_helpers.load_preset_bytes(preset_dir, filename)
        assert len(raw) > 100
