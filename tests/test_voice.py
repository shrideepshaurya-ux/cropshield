"""Phase 6 Voice Tests: spoken script word limits & safety, TTS fallback/cache, STT echo-back & zero disk audio."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from src.decision.policy import ACTION_DELAY, ACTION_EXPERT, ACTION_INTERVENE
from src.i18n.catalog import SUPPORTED_LANGS, t
from src.inference.pipeline import SprayerPipeline
from src.voice.intents import handle_voice_intent, match_voice_intent
from src.voice.stt import transcribe
from src.voice.summary import BRIEF_MAX_WORDS, build_spoken_summary
from src.voice.tts import FIXED_PHRASE_CACHE, apply_pronunciation_lexicon, synthesize
from src.weather.spray_window import IST

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_hourly(now: datetime, rain_mm: float = 0.0, prob: float = 5.0) -> dict:
    return {
        "time": [(now + timedelta(hours=i)).isoformat() for i in range(48)],
        "temperature_2m": [23.0] * 48,
        "relative_humidity_2m": [65.0] * 48,
        "wind_speed_10m": [5.0] * 48,
        "precipitation_probability": [prob] * 48,
        "rain": [rain_mm] * 48,
    }


def test_spoken_summary_scenarios_word_limit_safety_and_disclaimer() -> None:
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    pdir = REPO_ROOT / "app" / "assets" / "demo_presets"
    now = datetime.now(IST).replace(minute=0, second=0, microsecond=0)
    wx_good = {
        "source": "open-meteo",
        "temperature_c": 24.0,
        "relative_humidity_pct": 65.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": 10.0,
        "forecast_total_rain_mm": 0.0,
        "hourly": _make_hourly(now),
    }
    wx_rain = {
        "source": "open-meteo",
        "temperature_c": 24.0,
        "relative_humidity_pct": 85.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 2.0,
        "forecast_max_rain_prob_pct": 90.0,
        "forecast_total_rain_mm": 6.0,
        "hourly": _make_hourly(now, rain_mm=2.0, prob=90.0),
    }

    scenarios = {
        "healthy": pipe.run_bytes((pdir / "02_healthy_grape.jpg").read_bytes(), weather_data=wx_good, field_mode=False, use_field_adapter=False),
        "spray": pipe.run_bytes((pdir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes(), weather_data=wx_good, field_mode=False, use_field_adapter=False),
        "delay": pipe.run_bytes((pdir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes(), weather_data=wx_rain, field_mode=False, use_field_adapter=False),
        "abstain": pipe.run_bytes((pdir / "03_blurry_tomato_leaf.jpg").read_bytes(), weather_data=wx_good),
        "unsupported_crop": pipe.run_bytes((pdir / "07_real_onion_field_ood.jpg").read_bytes(), weather_data=wx_good),
    }
    assert scenarios["spray"].decision.action == ACTION_INTERVENE
    assert scenarios["delay"].decision.action == ACTION_DELAY
    assert scenarios["unsupported_crop"].decision.action == ACTION_EXPERT

    for sc_name, res in scenarios.items():
        for lang in SUPPORTED_LANGS:
            brief = build_spoken_summary(res, lang=lang, variant="brief")
            txt = brief["text"]
            assert brief["word_count"] <= BRIEF_MAX_WORDS, f"{sc_name}/{lang} exceeded {BRIEF_MAX_WORDS} words: {brief['word_count']}"
            assert txt.endswith(t("voice.closing_disclaimer", lang))
            assert brief["sections"]["safety"] in txt
            assert txt.index(brief["sections"]["safety"]) < txt.index(brief["sections"]["disclaimer"])

            if sc_name != "spray":
                assert brief["chemical_spoken"] is False
                assert "Mancozeb" not in txt
                assert "30.0" not in txt
            else:
                assert brief["chemical_spoken"] is True
                assert "Mancozeb" in txt
                assert "30.0" in txt


def test_tts_lexicon_missing_voice_fallback_and_zero_disk_audio(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CROPSHIELD_VOICE_ENABLED", "true")
    lex_en = apply_pronunciation_lexicon("Mancozeb 75% WG (FRAC M03) at 2.0 g/L", "en")
    assert "seventy five percent" in lex_en
    assert "grams per litre" in lex_en

    # Missing voice directory -> MUST NOT use wrong-language voice; returns text fallback notice
    miss = synthesize("Hello farmer", lang="hi", piper_dir=tmp_path)
    assert miss["available"] is False
    assert miss["audio_bytes"] is None
    assert miss["notice_key"] == "voice.no_voice_notice"

    # Real Piper synthesis stays strictly in RAM (no new .wav/.mp3 files written to repo)
    wav_files_before = set(REPO_ROOT.rglob("*.wav")) | set(REPO_ROOT.rglob("*.mp3"))
    FIXED_PHRASE_CACHE.clear()

    out_norm = synthesize(t("voice.closing_disclaimer", "en"), lang="en", speed=1.0, fixed_phrase_key="voice.closing_disclaimer")
    out_slow = synthesize(t("voice.closing_disclaimer", "en"), lang="en", speed=0.78, fixed_phrase_key="voice.closing_disclaimer")
    assert out_norm["available"] is True and out_norm["audio_bytes"] is not None
    assert out_slow["available"] is True and out_slow["audio_bytes"] is not None
    assert len(out_slow["audio_bytes"]) > len(out_norm["audio_bytes"])
    assert ("voice.closing_disclaimer", "en", 1.0) in FIXED_PHRASE_CACHE

    # User-specific script (no fixed_phrase_key) MUST NOT enter FIXED_PHRASE_CACHE
    cache_keys_before = set(FIXED_PHRASE_CACHE.keys())
    _ = synthesize("Your tomato leaf looks healthy.", lang="en", speed=1.0)
    assert set(FIXED_PHRASE_CACHE.keys()) == cache_keys_before

    wav_files_after = set(REPO_ROOT.rglob("*.wav")) | set(REPO_ROOT.rglob("*.mp3"))
    assert wav_files_after == wav_files_before


def test_stt_in_memory_roundtrip_low_confidence_and_voice_intents(monkeypatch) -> None:
    monkeypatch.setenv("CROPSHIELD_VOICE_ENABLED", "true")
    monkeypatch.setenv("CROPSHIELD_STT_ENABLED", "true")
    # 1. Empty / silent audio -> retry message
    silent = transcribe(b"", lang="en")
    assert silent["low_confidence"] is True
    assert silent["message_key"] == "voice.stt_retry"

    # 2. STT_ENABLED = false -> disabled notice
    monkeypatch.setenv("CROPSHIELD_STT_ENABLED", "false")
    dis = transcribe(b"RIFF" + b"\x00" * 100, lang="en")
    assert dis["available"] is False
    assert dis["message_key"] == "voice.stt_disabled"
    monkeypatch.setenv("CROPSHIELD_STT_ENABLED", "true")

    # 3. Synthesize + in-memory STT round-trip
    wav = synthesize("What is the result?", lang="en")["audio_bytes"]
    assert wav is not None
    stt_res = transcribe(wav, lang="en")
    assert stt_res["available"] is True
    assert "result" in stt_res["text"].lower()

    # 4. Intent matcher across en/hi/mr
    assert match_voice_intent("What is the result?") == "what_is_result"
    assert match_voice_intent("What should I do?") == "what_should_i_do"
    assert match_voice_intent("Tell me more") == "tell_me_more"
    assert match_voice_intent("Repeat") == "repeat"
    assert match_voice_intent("Slower") == "slower"
    assert match_voice_intent("Stop") == "stop"
    assert match_voice_intent("When should I spray?") == "when_to_spray"
    assert match_voice_intent("Is it safe?") == "is_it_safe"
    assert match_voice_intent("धीरे बोलो") == "slower"
    assert match_voice_intent("कधी फवारणी करावी") == "when_to_spray"
    assert match_voice_intent("What is the dose for tomato early blight?") is None

    # 5. Stop & Slower intent actions
    stop_out = handle_voice_intent("stop", None, lang="en")
    assert stop_out["action"] == "stop"
    slow_out = handle_voice_intent("slower", None, lang="en", last_spoken_text="Test summary.")
    assert slow_out["speed"] < 1.0


def test_voice_mode_enabled_in_en_hi_and_integrated_in_ui() -> None:
    from src.config.features import get_feature_flags

    flags = get_feature_flags(REPO_ROOT / "configs" / "features.yaml")
    assert flags.VOICE_ENABLED is True
    assert flags.STT_ENABLED is True
    assert flags.CHAT_LLM_ENABLED is False
    assert SUPPORTED_LANGS == ("en", "hi")

    view_path = REPO_ROOT / "app" / "views" / "voice_assistant.py"
    panel_path = REPO_ROOT / "app" / "components" / "voice_panel.py"
    assert view_path.is_file()
    assert panel_path.is_file()
    # Read-only guarantee on UI Voice modules too (never imports hardware relay)
    for p in (view_path, panel_path):
        txt = p.read_text(encoding="utf-8")
        assert "relay_controller" not in txt and "WaterRelayController" not in txt

    for lang in SUPPORTED_LANGS:
        summary = build_spoken_summary(None, lang=lang, variant="brief")
        tts_out = synthesize(summary["text"], lang=lang)
        if tts_out["available"]:
            assert tts_out["audio_bytes"] and tts_out["audio_bytes"][:4] == b"RIFF"
        else:
            assert tts_out["audio_bytes"] is None
            assert tts_out["notice_key"] in ("voice.no_voice_notice", "voice.voice_disabled")
