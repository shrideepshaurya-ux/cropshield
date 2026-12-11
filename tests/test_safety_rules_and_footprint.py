"""Global Safety Rules tests: static import isolation, feature flags, disclaimer, and footprint bounds."""

from __future__ import annotations

import ast
import os
import time
from pathlib import Path

import psutil

from src.advisory.lookup import ADVISORY_DISCLAIMER, load_advisory_table
from src.config.features import get_feature_flags
from src.decision.policy import ACTION_DELAY, ACTION_EXPERT, ACTION_INTERVENE, ACTION_MONITOR
from src.hardware.relay_controller import WaterRelayController
from src.i18n.catalog import SUPPORTED_LANGS, t
from src.inference.pipeline import SprayerPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_feature_flags_defaults_and_env_override(monkeypatch) -> None:
    monkeypatch.delenv("VOICE_ENABLED", raising=False)
    monkeypatch.delenv("STT_ENABLED", raising=False)
    monkeypatch.delenv("CHAT_LLM_ENABLED", raising=False)
    monkeypatch.delenv("CROPSHIELD_VOICE_ENABLED", raising=False)
    monkeypatch.delenv("CROPSHIELD_STT_ENABLED", raising=False)
    monkeypatch.delenv("CROPSHIELD_CHAT_LLM_ENABLED", raising=False)

    flags = get_feature_flags(REPO_ROOT / "configs" / "features.yaml")
    assert flags.CHAT_LLM_ENABLED is False
    assert isinstance(flags.VOICE_ENABLED, bool)
    assert isinstance(flags.STT_ENABLED, bool)

    monkeypatch.setenv("CROPSHIELD_CHAT_LLM_ENABLED", "true")
    monkeypatch.setenv("CROPSHIELD_VOICE_ENABLED", "false")
    flags2 = get_feature_flags(REPO_ROOT / "configs" / "features.yaml")
    assert flags2.CHAT_LLM_ENABLED is True
    assert flags2.VOICE_ENABLED is False


def test_advisory_csv_schema_and_rule6_disclaimer() -> None:
    expected_disclaimer = (
        "Decision support, not a prescription. Use only products registered for this crop and pest. "
        "The product label overrides this advice."
    )
    assert ADVISORY_DISCLAIMER == expected_disclaimer
    assert t("legal.disclaimer", "en") == expected_disclaimer
    for lang in SUPPORTED_LANGS:
        assert len(t("legal.disclaimer", lang).strip()) > 20

    import csv
    csv_path = REPO_ROOT / "configs" / "advisory.csv"
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.reader(handle))
    header = raw_rows[0]
    for idx, r in enumerate(raw_rows[1:], start=2):
        assert len(r) == len(header), f"Row {idx} column count {len(r)} != {len(header)}"

    table = load_advisory_table(csv_path)
    assert len(table) == 14
    for cls_id, row in table.items():
        assert row.get("registration_check_url", "").startswith("https://"), cls_id


def test_static_import_read_only_isolation() -> None:
    """Report, chatbot, and voice modules must NEVER import or call the relay controller."""
    forbidden_tokens = ("relay_controller", "WaterRelayController", "src.hardware")
    target_dirs = [
        REPO_ROOT / "src" / "reporting",
        REPO_ROOT / "src" / "chat",
        REPO_ROOT / "src" / "voice",
    ]
    checked = 0
    for d in target_dirs:
        if not d.is_dir():
            continue
        for py_path in sorted(d.rglob("*.py")):
            checked += 1
            src_text = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src_text, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for tok in forbidden_tokens:
                            assert tok not in alias.name, f"Forbidden import {alias.name} in {py_path}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for tok in forbidden_tokens:
                        assert tok not in mod, f"Forbidden import-from {mod} in {py_path}"
                    for alias in node.names:
                        assert alias.name != "WaterRelayController", f"Forbidden symbol import in {py_path}"
                elif isinstance(node, ast.Name) and node.id == "WaterRelayController":
                    raise AssertionError(f"Forbidden WaterRelayController reference in {py_path}")
    assert checked >= 1


def test_relay_stays_off_unless_consider_intervention() -> None:
    ctl = WaterRelayController(dry_run=True)
    for act in (ACTION_MONITOR, ACTION_DELAY, ACTION_EXPERT):
        res = ctl.evaluate_and_actuate(act, quality_passed=True, abstained=False)
        assert res.pump_on is False
    res_q = ctl.evaluate_and_actuate(ACTION_INTERVENE, quality_passed=False, abstained=False)
    assert res_q.pump_on is False
    res_abs = ctl.evaluate_and_actuate(ACTION_INTERVENE, quality_passed=True, abstained=True)
    assert res_abs.pump_on is False
    res_ok = ctl.evaluate_and_actuate(ACTION_INTERVENE, quality_passed=True, abstained=False)
    assert res_ok.pump_on is True


def test_pipeline_memory_and_latency_sanity() -> None:
    proc = psutil.Process(os.getpid())
    t0 = time.perf_counter()
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    init_ms = (time.perf_counter() - t0) * 1000.0
    preset = (REPO_ROOT / "app" / "assets" / "demo_presets" / "01_clear_diseased_tomato_early_blight.jpg").read_bytes()
    t1 = time.perf_counter()
    res = pipe.run_bytes(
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
        field_mode=False,
        use_field_adapter=False,
    )
    run_ms = (time.perf_counter() - t1) * 1000.0
    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    assert res.decision is not None
    # Keep within reasonable Streamlit Cloud ~1 GB ceiling
    assert rss_mb < 900.0
    assert init_ms < 15000.0
    assert run_ms < 5000.0
