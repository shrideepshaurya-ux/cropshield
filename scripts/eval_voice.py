"""Phase 6 Voice Evaluation -> models/metadata/voice_eval.json (honest metrics + Wilson 95% CIs)."""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.decision.policy import ACTION_DELAY, ACTION_EXPERT, ACTION_INTERVENE, ACTION_MONITOR
from src.i18n.catalog import SUPPORTED_LANGS, t
from src.inference.pipeline import SprayerPipeline
from src.voice.intents import match_voice_intent
from src.voice.stt import transcribe
from src.voice.summary import BRIEF_MAX_WORDS, build_spoken_summary
from src.voice.tts import is_voice_available, synthesize
from src.weather.spray_window import IST


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _word_error_rate(ref: str, hyp: str) -> float:
    import re

    r_words = re.findall(r"[^\s.,!?।\"']+", ref.lower())
    h_words = re.findall(r"[^\s.,!?।\"']+", hyp.lower())
    if not r_words:
        return 0.0 if not h_words else 1.0
    dp = np.zeros((len(r_words) + 1, len(h_words) + 1), dtype=int)
    for i in range(len(r_words) + 1):
        dp[i, 0] = i
    for j in range(len(h_words) + 1):
        dp[0, j] = j
    for i in range(1, len(r_words) + 1):
        for j in range(1, len(h_words) + 1):
            cost = 0 if r_words[i - 1] == h_words[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[len(r_words), len(h_words)] / len(r_words))


def main() -> None:
    pipe = SprayerPipeline(repo_root=REPO_ROOT)
    pdir = REPO_ROOT / "app" / "assets" / "demo_presets"
    now = datetime.now(IST).replace(minute=0, second=0, microsecond=0)
    hourly_ok = {
        "time": [(now + timedelta(hours=i)).isoformat() for i in range(48)],
        "temperature_2m": [23.0] * 48,
        "relative_humidity_2m": [65.0] * 48,
        "wind_speed_10m": [5.0] * 48,
        "precipitation_probability": [5.0] * 48,
        "rain": [0.0] * 48,
    }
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
        "hourly": {**hourly_ok, "rain": [2.0] * 48, "precipitation_probability": [90.0] * 48},
    }

    # Build 6 scenarios including viral (using stub predictor for viral scenario)
    class _ViralPredictor:
        backbone_name = "stub"
        backend = "stub"
        temperature = 1.0
        classes = ["Grape___healthy", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___healthy"]
        is_ready = True

        def predict_logits(self, _rgb: np.ndarray) -> tuple[np.ndarray, float]:
            return np.array([-3.0, 9.5, -3.0]), 1.0

    viral_pipe = SprayerPipeline(repo_root=REPO_ROOT, predictor=_ViralPredictor())
    scenarios = {
        "healthy": pipe.run_bytes((pdir / "02_healthy_grape.jpg").read_bytes(), weather_data=wx_good, field_mode=False, use_field_adapter=False),
        "spray": pipe.run_bytes((pdir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes(), weather_data=wx_good, field_mode=False, use_field_adapter=False),
        "delay_rain": pipe.run_bytes((pdir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes(), weather_data=wx_rain, field_mode=False, use_field_adapter=False),
        "abstain_blur": pipe.run_bytes((pdir / "03_blurry_tomato_leaf.jpg").read_bytes(), weather_data=wx_good),
        "unsupported_crop": pipe.run_bytes((pdir / "07_real_onion_field_ood.jpg").read_bytes(), weather_data=wx_good),
        "viral": viral_pipe.run_bytes((pdir / "01_clear_diseased_tomato_early_blight.jpg").read_bytes(), weather_data=wx_good, field_mode=False, use_field_adapter=False, use_crop_gate=False),
    }

    # 1. Summary correctness across 6 scenarios x 3 languages = 18
    summary_rows: list[dict[str, Any]] = []
    sum_ok = 0
    for sc_name, res in scenarios.items():
        for lang in SUPPORTED_LANGS:
            b = build_spoken_summary(res, lang=lang, variant="brief")
            txt = b["text"]
            under_limit = b["word_count"] <= BRIEF_MAX_WORDS
            has_disc = txt.endswith(t("voice.closing_disclaimer", lang))
            has_safe = b["sections"]["safety"] in txt
            no_chem_leak = True if sc_name == "spray" else (not b["chemical_spoken"] and "Mancozeb" not in txt and "fungicide" not in txt.lower())
            passed = under_limit and has_disc and has_safe and no_chem_leak
            if passed:
                sum_ok += 1
            summary_rows.append(
                {
                    "scenario": sc_name,
                    "lang": lang,
                    "word_count": b["word_count"],
                    "under_90_words": under_limit,
                    "has_safety_and_disclaimer": has_disc and has_safe,
                    "no_chemical_leak": no_chem_leak,
                    "passed": passed,
                }
            )

    # 2. TTS voice availability & latency per language (warm + repeated calls)
    tts_eval: dict[str, Any] = {}
    for lang in SUPPORTED_LANGS:
        avail = is_voice_available(lang)
        sample = build_spoken_summary(scenarios["spray"], lang=lang, variant="brief")["text"]
        # Warm load
        t0 = time.perf_counter()
        first = synthesize(sample, lang=lang, speed=1.0)
        first_ms = (time.perf_counter() - t0) * 1000.0
        # Warm cached voice synthesis
        lats: list[float] = []
        for _ in range(3):
            ts = time.perf_counter()
            out = synthesize(sample, lang=lang, speed=1.0)
            lats.append((time.perf_counter() - ts) * 1000.0)
        tts_eval[lang] = {
            "voice_available": avail,
            "backend": first["backend"],
            "first_call_load_plus_synth_ms": round(first_ms, 2),
            "warm_median_synth_ms": round(sorted(lats)[1], 2),
            "wav_bytes": len(out["audio_bytes"] or b""),
            "native_speaker_clarity_rating": "Pending human native-speaker review (needs native-speaker/agronomist review)",
        }

    # 3. STT WER & Intent Accuracy on Piper-synthesized test utterances across en/hi/mr
    # Note: honestly states 1 synthetic TTS speaker per language; 0 human microphone speakers recorded in repo.
    stt_prompts = [
        ("en", "What is the result?", "what_is_result"),
        ("en", "What should I do?", "what_should_i_do"),
        ("en", "Tell me more", "tell_me_more"),
        ("en", "Repeat", "repeat"),
        ("en", "Slower", "slower"),
        ("en", "Stop", "stop"),
        ("en", "When should I spray?", "when_to_spray"),
        ("en", "Is it safe?", "is_it_safe"),
        ("en", "What is the dose for tomato early blight?", None),
        ("hi", "नतीजा क्या है?", "what_is_result"),
        ("hi", "मुझे क्या करना चाहिए?", "what_should_i_do"),
        ("hi", "और बताओ", "tell_me_more"),
        ("hi", "फिर से बोलो", "repeat"),
        ("hi", "धीरे बोलो", "slower"),
        ("hi", "रुको", "stop"),
        ("hi", "कब छिड़काव करें?", "when_to_spray"),
        ("hi", "क्या यह सुरक्षित है?", "is_it_safe"),
        ("mr", "निकाल काय आहे?", "what_is_result"),
        ("mr", "मी काय करू?", "what_should_i_do"),
        ("mr", "आणखी सांगा", "tell_me_more"),
        ("mr", "पुन्हा सांगा", "repeat"),
        ("mr", "हळू बोला", "slower"),
        ("mr", "थांबा", "stop"),
        ("mr", "कधी फवारणी करावी?", "when_to_spray"),
        ("mr", "हे सुरक्षित आहे का?", "is_it_safe"),
    ]

    stt_results: list[dict[str, Any]] = []
    per_lang_wers: dict[str, list[float]] = {l: [] for l in SUPPORTED_LANGS}
    intent_ok = 0
    per_lang_intent: dict[str, list[int]] = {l: [] for l in SUPPORTED_LANGS}

    for lang, utt, exp_intent in stt_prompts:
        wav = synthesize(utt, lang=lang, speed=1.0)["audio_bytes"]
        stt_out = transcribe(wav or b"", lang=lang)
        hyp = stt_out["text"]
        wer = _word_error_rate(utt, hyp)
        pred_intent = match_voice_intent(hyp)
        i_match = pred_intent == exp_intent
        if i_match:
            intent_ok += 1
        per_lang_wers[lang].append(wer)
        per_lang_intent[lang].append(1 if i_match else 0)
        stt_results.append(
            {
                "lang": lang,
                "reference": utt,
                "hypothesis": hyp,
                "wer": round(wer, 4),
                "confidence": stt_out["confidence"],
                "expected_intent": exp_intent,
                "predicted_intent": pred_intent,
                "intent_match": i_match,
            }
        )

    all_wers = [r["wer"] for r in stt_results]
    report = {
        "evaluated_at_ist": datetime.now(IST).isoformat(),
        "speaker_disclosure": {
            "synthetic_tts_voices_evaluated": 3,
            "human_microphone_speakers_recorded": 0,
            "farmer_comprehension_test_n": 0,
            "note": "STT WER/intent metrics measured on Piper-synthesized audio (1 voice per language) due to headless sandbox without human speakers; human multi-accent field STT and farmer comprehension testing remain Pending.",
        },
        "summary_correctness": {
            "n_cases": len(summary_rows),
            "passed_count": sum_ok,
            "pass_rate_95_wilson_ci": wilson_ci(sum_ok, len(summary_rows)),
            "cases": summary_rows,
        },
        "tts_evaluation": tts_eval,
        "stt_evaluation": {
            "backend": "faster_whisper_tiny_int8",
            "n_utterances": len(stt_results),
            "mean_wer_overall": round(float(np.mean(all_wers)), 4),
            "intent_accuracy_95_wilson_ci": wilson_ci(intent_ok, len(stt_results)),
            "per_language": {
                lang: {
                    "n": len(per_lang_wers[lang]),
                    "mean_wer": round(float(np.mean(per_lang_wers[lang])), 4),
                    "intent_accuracy_95_wilson_ci": wilson_ci(sum(per_lang_intent[lang]), len(per_lang_intent[lang])),
                }
                for lang in SUPPORTED_LANGS
            },
            "utterances": stt_results,
        },
    }

    out_path = REPO_ROOT / "models" / "metadata" / "voice_eval.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(
        {
            "summary_pass_ci": report["summary_correctness"]["pass_rate_95_wilson_ci"],
            "tts_eval": tts_eval,
            "stt_overall": {
                "n": len(stt_results),
                "mean_wer": report["stt_evaluation"]["mean_wer_overall"],
                "intent_acc_ci": report["stt_evaluation"]["intent_accuracy_95_wilson_ci"],
                "per_language": report["stt_evaluation"]["per_language"],
            },
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
