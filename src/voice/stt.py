"""Phase 6C: In-memory Speech-to-Text (behind STT_ENABLED) using Bhashini ASR or quantized Whisper tiny."""

from __future__ import annotations

import base64
import io
import math
import os
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import requests

from src.config.features import get_feature_flags
from src.i18n.catalog import normalize_lang

REPO_ROOT = Path(__file__).resolve().parents[2]
WHISPER_DIR = REPO_ROOT / "models" / "voice" / "whisper_tiny"
_BHASHINI_URL = "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"

_WHISPER_MODEL: Any = None


def _read_bhashini_asr_creds() -> tuple[str | None, str | None]:
    api_key = os.environ.get("BHASHINI_API_KEY") or os.environ.get("CROPSHIELD_STT_API_KEY")
    service_id = os.environ.get("BHASHINI_ASR_SERVICE_ID")
    if not api_key:
        try:
            import streamlit as st  # type: ignore

            if "BHASHINI_API_KEY" in st.secrets:
                api_key = str(st.secrets["BHASHINI_API_KEY"])
            if "BHASHINI_ASR_SERVICE_ID" in st.secrets:
                service_id = str(st.secrets["BHASHINI_ASR_SERVICE_ID"])
        except Exception:
            pass
    return (api_key.strip() if api_key else None), (service_id.strip() if service_id else None)


def _try_bhashini_asr(audio_bytes: bytes, lang: str, timeout: int = 10) -> str | None:
    api_key, service_id = _read_bhashini_asr_creds()
    if not api_key:
        return None
    asr_cfg: dict[str, Any] = {"language": {"sourceLanguage": lang}}
    if service_id:
        asr_cfg["serviceId"] = service_id
    payload = {
        "pipelineTasks": [{"taskType": "asr", "config": asr_cfg}],
        "inputData": {"audio": [{"audioContent": base64.b64encode(audio_bytes).decode("ascii")}]},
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
        return str(data["pipelineResponse"][0]["output"][0]["source"]).strip()
    except Exception:
        return None


def _get_whisper_model(whisper_dir: Path = WHISPER_DIR) -> Any | None:
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    if not whisper_dir.is_dir() or not any(whisper_dir.rglob("model.bin")):
        return None
    try:
        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            download_root=str(whisper_dir),
            local_files_only=True,
        )
        return _WHISPER_MODEL
    except Exception:
        return None


def _decode_audio_to_16k_f32(audio_bytes: bytes) -> np.ndarray:
    """Decode WAV/PCM/WebM/MP3 bytes purely in RAM to 16 kHz mono float32 without av metadata_errors bug."""
    bio = io.BytesIO(audio_bytes)
    if audio_bytes[:4] == b"RIFF":
        with wave.open(bio, "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sw == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
    else:
        import av

        bio.seek(0)
        chunks: list[np.ndarray] = []
        sr = 16000
        with av.open(bio, mode="r") as container:
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
            for frame in container.decode(audio=0):
                for r_frame in resampler.resample(frame):
                    chunks.append(r_frame.to_ndarray().reshape(-1))
        arr = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)
        return arr

    if sr != 16000 and len(arr) > 0:
        from scipy.signal import resample_poly

        g = math.gcd(16000, sr)
        arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
    return arr


def transcribe(
    audio_bytes: bytes,
    lang: str = "en",
    min_confidence: float = 0.35,
    whisper_dir: Path = WHISPER_DIR,
) -> dict[str, Any]:
    """Transcribe in-memory microphone audio bytes with language hint; never saves audio to disk."""
    t0 = time.perf_counter()
    code = normalize_lang(lang)
    flags = get_feature_flags(REPO_ROOT / "configs" / "features.yaml")
    if not flags.STT_ENABLED:
        return {
            "available": False,
            "text": "",
            "confidence": 0.0,
            "low_confidence": True,
            "backend": "disabled",
            "lang": code,
            "message_key": "voice.stt_disabled",
            "latency_ms": 0.0,
        }

    if not audio_bytes or len(audio_bytes) < 64:
        return {
            "available": True,
            "text": "",
            "confidence": 0.0,
            "low_confidence": True,
            "backend": "none",
            "lang": code,
            "message_key": "voice.stt_retry",
            "latency_ms": 0.0,
        }

    # 1. Hosted Bhashini / AI4Bharat IndicWhisper ASR (if configured)
    hosted_txt = _try_bhashini_asr(audio_bytes, code)
    if hosted_txt is not None:
        low_c = len(hosted_txt.strip()) == 0
        return {
            "available": True,
            "text": hosted_txt.strip(),
            "confidence": 0.85 if not low_c else 0.0,
            "low_confidence": low_c,
            "backend": "bhashini_indic_asr",
            "lang": code,
            "message_key": "voice.stt_retry" if low_c else "voice.stt_echo_prompt",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 2. Local quantized Whisper tiny INT8 strictly in-memory via float32 16kHz PCM
    model = _get_whisper_model(whisper_dir=whisper_dir)
    if model is not None:
        try:
            audio_f32 = _decode_audio_to_16k_f32(audio_bytes)
            if len(audio_f32) < 160:
                return {
                    "available": True,
                    "text": "",
                    "confidence": 0.0,
                    "low_confidence": True,
                    "backend": "faster_whisper_tiny_int8",
                    "lang": code,
                    "message_key": "voice.stt_retry",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            segments, _info = model.transcribe(
                audio_f32,
                language=code,
                beam_size=1,
                vad_filter=False,
            )
            seg_list = list(segments)
            txt = " ".join(s.text.strip() for s in seg_list if s.text).strip()
            if seg_list:
                probs = [
                    math.exp(float(s.avg_logprob)) * (1.0 - float(s.no_speech_prob))
                    for s in seg_list
                ]
                conf = float(sum(probs) / len(probs))
            else:
                conf = 0.0
            low_c = (not txt) or (conf < min_confidence)
            return {
                "available": True,
                "text": txt,
                "confidence": round(conf, 4),
                "low_confidence": low_c,
                "backend": "faster_whisper_tiny_int8",
                "lang": code,
                "message_key": "voice.stt_retry" if low_c else "voice.stt_echo_prompt",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception:
            pass

    return {
        "available": False,
        "text": "",
        "confidence": 0.0,
        "low_confidence": True,
        "backend": "unavailable",
        "lang": code,
        "message_key": "voice.stt_unavailable",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
