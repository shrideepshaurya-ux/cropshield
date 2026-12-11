"""Phase 6B: Pluggable TTS (Hosted Bhashini/IndicTTS + Offline Piper ONNX fallback) with lexicon & fixed-phrase cache."""

from __future__ import annotations

import base64
import functools
import io
import json
import os
import re
import time
import wave
from pathlib import Path
from typing import Any

import requests

from src.config.features import get_feature_flags
from src.i18n.catalog import normalize_lang

REPO_ROOT = Path(__file__).resolve().parents[2]
LEXICON_DIR = REPO_ROOT / "voice"
PIPER_DIR = REPO_ROOT / "models" / "voice" / "piper"

_BHASHINI_URL = "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"

# Cache ONLY fixed static phrases (e.g. disclaimer, safety reminders) — never user scan audio!
FIXED_PHRASE_CACHE: dict[tuple[str, str, float], bytes] = {}
_PIPER_VOICES: dict[str, Any] = {}


@functools.lru_cache(maxsize=8)
def load_lexicon(lang: str) -> dict[str, str]:
    code = normalize_lang(lang)
    path = LEXICON_DIR / f"lexicon_{code}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def apply_pronunciation_lexicon(text: str, lang: str) -> str:
    """Replace technical ingredient names, FRAC/IRAC codes, and units with spoken-friendly lexicon forms."""
    lex = load_lexicon(lang)
    out = str(text or "")
    for src in sorted(lex.keys(), key=len, reverse=True):
        dst = lex[src]
        pattern = re.compile(r"(?<!\w)" + re.escape(src) + r"(?!\w)")
        out = pattern.sub(dst, out)
    return re.sub(r"\s+", " ", out).strip()


def _read_bhashini_credentials() -> tuple[str | None, str | None]:
    api_key = os.environ.get("BHASHINI_API_KEY") or os.environ.get("CROPSHIELD_TTS_API_KEY")
    service_id = os.environ.get("BHASHINI_TTS_SERVICE_ID")
    if not api_key:
        try:
            import streamlit as st  # type: ignore

            if "BHASHINI_API_KEY" in st.secrets:
                api_key = str(st.secrets["BHASHINI_API_KEY"])
            if "BHASHINI_TTS_SERVICE_ID" in st.secrets:
                service_id = str(st.secrets["BHASHINI_TTS_SERVICE_ID"])
        except Exception:
            pass
    return (api_key.strip() if api_key else None), (service_id.strip() if service_id else None)


def _try_bhashini_tts(text: str, lang: str, timeout: int = 8) -> bytes | None:
    api_key, service_id = _read_bhashini_credentials()
    if not api_key:
        return None
    tts_cfg: dict[str, Any] = {
        "language": {"sourceLanguage": lang},
        "gender": "female",
        "samplingRate": 16000,
    }
    if service_id:
        tts_cfg["serviceId"] = service_id
    payload = {
        "pipelineTasks": [{"taskType": "tts", "config": tts_cfg}],
        "inputData": {"input": [{"source": text}]},
    }
    try:
        resp = requests.post(
            _BHASHINI_URL,
            headers={"Authorization": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        audio_b64 = data["pipelineResponse"][0]["audio"][0]["audioContent"]
        return base64.b64decode(audio_b64)
    except Exception:
        return None


def _get_piper_voice(lang: str, piper_dir: Path = PIPER_DIR) -> Any | None:
    """Load native Piper ONNX voice strictly for `lang` (never uses a wrong-language voice).

    Retains at most one active language voice in RAM to stay within Streamlit Cloud memory limits.
    """
    code = normalize_lang(lang)
    if code in _PIPER_VOICES:
        return _PIPER_VOICES[code]
    onnx_path = piper_dir / code / "voice.onnx"
    cfg_path = piper_dir / code / "voice.onnx.json"
    if not (onnx_path.is_file() and cfg_path.is_file()):
        return None
    try:
        from piper_tts import PiperVoice

        _PIPER_VOICES.clear()
        voice = PiperVoice.load(str(onnx_path), config_path=str(cfg_path))
        _PIPER_VOICES[code] = voice
        return voice
    except Exception:
        return None


def is_voice_available(lang: str, piper_dir: Path = PIPER_DIR) -> bool:
    """Check whether a native voice (hosted Bhashini or local Piper) exists for `lang`."""
    code = normalize_lang(lang)
    api_key, _ = _read_bhashini_credentials()
    if api_key:
        return True
    return (piper_dir / code / "voice.onnx").is_file() and (piper_dir / code / "voice.onnx.json").is_file()


def synthesize(
    text: str,
    lang: str = "en",
    speed: float = 1.0,
    fixed_phrase_key: str | None = None,
    piper_dir: Path = PIPER_DIR,
) -> dict[str, Any]:
    """Synthesize spoken WAV audio in memory. Returns audio_bytes=None if disabled or no native voice exists."""
    t0 = time.perf_counter()
    code = normalize_lang(lang)
    flags = get_feature_flags(REPO_ROOT / "configs" / "features.yaml")
    if not flags.VOICE_ENABLED:
        return {
            "available": False,
            "audio_bytes": None,
            "mime": "audio/wav",
            "backend": "disabled",
            "lang": code,
            "notice_key": "voice.voice_disabled",
            "latency_ms": 0.0,
        }

    spd = float(max(0.6, min(float(speed), 1.5)))
    spoken_text = apply_pronunciation_lexicon(text, code)
    if not spoken_text:
        return {
            "available": False,
            "audio_bytes": None,
            "mime": "audio/wav",
            "backend": "empty",
            "lang": code,
            "notice_key": "voice.no_voice_notice",
            "latency_ms": 0.0,
        }

    # Check fixed-phrase cache ONLY for static non-user phrases
    if fixed_phrase_key:
        cache_k = (fixed_phrase_key, code, round(spd, 2))
        if cache_k in FIXED_PHRASE_CACHE:
            return {
                "available": True,
                "audio_bytes": FIXED_PHRASE_CACHE[cache_k],
                "mime": "audio/wav",
                "backend": "fixed_phrase_cache",
                "lang": code,
                "notice_key": "voice.audio_ready",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    # 1. Hosted Bhashini / AI4Bharat IndicTTS (if API key configured in env / st.secrets)
    hosted_bytes = _try_bhashini_tts(spoken_text, code)
    if hosted_bytes:
        if fixed_phrase_key:
            FIXED_PHRASE_CACHE[(fixed_phrase_key, code, round(spd, 2))] = hosted_bytes
        return {
            "available": True,
            "audio_bytes": hosted_bytes,
            "mime": "audio/wav",
            "backend": "bhashini_indictts",
            "lang": code,
            "notice_key": "voice.audio_ready",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 2. Offline open fallback: Piper ONNX strictly matching `code` (never wrong-language voice!)
    voice = _get_piper_voice(code, piper_dir=piper_dir)
    if voice is not None:
        try:
            from piper_tts import SynthesisConfig

            length_scale = round(1.0 / spd, 3)
            syn_cfg = SynthesisConfig(length_scale=length_scale)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize_wav(spoken_text, wf, syn_config=syn_cfg)
            wav_bytes = buf.getvalue()
            if fixed_phrase_key:
                FIXED_PHRASE_CACHE[(fixed_phrase_key, code, round(spd, 2))] = wav_bytes
            return {
                "available": True,
                "audio_bytes": wav_bytes,
                "mime": "audio/wav",
                "backend": f"piper_onnx_{code}",
                "lang": code,
                "notice_key": "voice.audio_ready",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception:
            pass

    # 3. No native voice for this language -> text fallback notice (never use wrong language!)
    return {
        "available": False,
        "audio_bytes": None,
        "mime": "audio/wav",
        "backend": "text_fallback_no_native_voice",
        "lang": code,
        "notice_key": "voice.no_voice_notice",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
