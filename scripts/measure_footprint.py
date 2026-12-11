"""Measure cold-start time, RSS memory, and per-stage latency across CropShield phases."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure CropShield memory, cold-start, and latency.")
    parser.add_argument("--phase", default="phase1_4", help="Tag for saved JSON report.")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional explicit output JSON path under models/metadata/.",
    )
    args = parser.parse_args()

    rss_baseline = _rss_mb()

    t0 = time.perf_counter()
    from src.config.features import get_feature_flags
    from src.i18n.catalog import SUPPORTED_LANGS
    from src.inference.pipeline import SprayerPipeline
    from src.reporting.pdf_export import generate_diagnostic_pdf_bytes
    from src.weather.spray_window import IST

    import_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    pipeline_init_ms = (time.perf_counter() - t1) * 1000.0
    rss_after_pipeline = _rss_mb()

    preset = (
        REPO_ROOT / "app" / "assets" / "demo_presets" / "01_clear_diseased_tomato_early_blight.jpg"
    ).read_bytes()
    now = datetime.now(IST).replace(minute=0, second=0, microsecond=0)
    wx_good = {
        "source": "open-meteo",
        "temperature_c": 24.0,
        "relative_humidity_pct": 65.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": 10.0,
        "forecast_total_rain_mm": 0.0,
        "hourly": {
            "time": [(now + timedelta(hours=i)).isoformat() for i in range(48)],
            "temperature_2m": [23.0] * 48,
            "relative_humidity_2m": [65.0] * 48,
            "wind_speed_10m": [5.0] * 48,
            "precipitation_probability": [5.0] * 48,
            "rain": [0.0] * 48,
        },
    }

    # Warm run + timed runs
    t_inf0 = time.perf_counter()
    res = pipe.run_bytes(
        preset,
        filename="01_clear_diseased_tomato_early_blight.jpg",
        weather_data=wx_good,
        field_mode=False,
        use_field_adapter=False,
        tank_litres=15.0,
        area_value=1.0,
        area_unit="acre",
    )
    first_infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    infer_runs_ms: list[float] = []
    for _ in range(5):
        ts = time.perf_counter()
        pipe.run_bytes(
            preset,
            filename="01_clear_diseased_tomato_early_blight.jpg",
            weather_data=wx_good,
            field_mode=False,
            use_field_adapter=False,
            tank_litres=15.0,
        )
        infer_runs_ms.append((time.perf_counter() - ts) * 1000.0)
    infer_runs_ms.sort()
    median_infer_ms = infer_runs_ms[len(infer_runs_ms) // 2]

    pdf_latencies_ms: dict[str, float] = {}
    for lang in SUPPORTED_LANGS:
        tp0 = time.perf_counter()
        pdf_bytes = generate_diagnostic_pdf_bytes(res, location_label="Pune Plot", lang=lang)
        pdf_latencies_ms[lang] = round((time.perf_counter() - tp0) * 1000.0, 2)
        assert pdf_bytes.startswith(b"%PDF-")

    rss_after_pdf = _rss_mb()

    optional_modules: dict[str, object] = {}
    flags = get_feature_flags()

    # Optional Phase 5 Chatbot measurement
    chat_dir = REPO_ROOT / "src" / "chat"
    if chat_dir.is_dir():
        try:
            tc0 = time.perf_counter()
            from src.chat.engine import CropShieldChatEngine

            chat_engine = CropShieldChatEngine(repo_root=REPO_ROOT)
            chat_init_ms = (time.perf_counter() - tc0) * 1000.0
            tq0 = time.perf_counter()
            ans = chat_engine.answer("What is the dose for tomato early blight?", lang="en", scan_result=res)
            chat_query_ms = (time.perf_counter() - tq0) * 1000.0
            optional_modules["chatbot"] = {
                "init_ms": round(chat_init_ms, 2),
                "query_ms": round(chat_query_ms, 2),
                "backend": getattr(chat_engine.retriever, "dense_backend", "unknown"),
                "confidence": ans.get("confidence_label"),
                "rss_after_mb": _rss_mb(),
            }
        except Exception as exc:
            optional_modules["chatbot_error"] = f"{type(exc).__name__}: {exc}"

    # Optional Phase 6 Voice measurement (TTS + STT)
    voice_dir = REPO_ROOT / "src" / "voice"
    if voice_dir.is_dir():
        try:
            tv0 = time.perf_counter()
            from src.voice.stt import transcribe
            from src.voice.summary import build_spoken_summary
            from src.voice.tts import synthesize

            script = build_spoken_summary(res, lang="en", variant="brief")
            tts_out = synthesize(script["text"], lang="en", speed=1.0)
            tts_ms = (time.perf_counter() - tv0) * 1000.0
            rss_after_tts = _rss_mb()
            ts0 = time.perf_counter()
            stt_out = transcribe(tts_out.get("audio_bytes") or b"", lang="en")
            stt_ms = (time.perf_counter() - ts0) * 1000.0
            optional_modules["voice"] = {
                "summary_plus_tts_ms": round(tts_ms, 2),
                "stt_ms": round(stt_ms, 2),
                "word_count": script.get("word_count"),
                "tts_available": bool(tts_out.get("audio_bytes")),
                "tts_backend": tts_out.get("backend"),
                "stt_available": bool(stt_out.get("available")),
                "stt_backend": stt_out.get("backend"),
                "rss_after_tts_mb": rss_after_tts,
                "rss_after_stt_mb": _rss_mb(),
            }
        except Exception as exc:
            optional_modules["voice_error"] = f"{type(exc).__name__}: {exc}"

    rss_final = _rss_mb()
    report = {
        "phase": args.phase,
        "measured_at_ist": datetime.now(IST).isoformat(),
        "flags": {
            "VOICE_ENABLED": flags.VOICE_ENABLED,
            "STT_ENABLED": flags.STT_ENABLED,
            "CHAT_LLM_ENABLED": flags.CHAT_LLM_ENABLED,
        },
        "cold_start": {
            "import_ms": round(import_ms, 2),
            "pipeline_init_ms": round(pipeline_init_ms, 2),
            "total_cold_start_ms": round(import_ms + pipeline_init_ms, 2),
        },
        "latency_ms": {
            "first_inference": round(first_infer_ms, 2),
            "median_inference_5_runs": round(median_infer_ms, 2),
            "pdf_export_by_lang": pdf_latencies_ms,
        },
        "memory_rss_mb": {
            "python_baseline": rss_baseline,
            "after_pipeline_init": rss_after_pipeline,
            "after_pdf_export": rss_after_pdf,
            "final_process_rss": rss_final,
            "pipeline_delta_mb": round(rss_after_pipeline - rss_baseline, 2),
        },
        "optional_modules": optional_modules,
    }

    out_path = (
        Path(args.output)
        if args.output
        else (REPO_ROOT / "models" / "metadata" / f"footprint_{args.phase}.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
