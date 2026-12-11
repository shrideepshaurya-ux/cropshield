"""Discover and download lightweight Piper ONNX voices (en/hi/mr where available) and Whisper tiny INT8."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPER_DIR = REPO_ROOT / "models" / "voice" / "piper"
WHISPER_DIR = REPO_ROOT / "models" / "voice" / "whisper_tiny"


def download_piper_voices() -> dict[str, dict[str, object]]:
    api = HfApi()
    all_files = api.list_repo_files("rhasspy/piper-voices")

    # Select one lightweight voice per language ONLY if a native voice exists for that language
    candidates = {
        "en": "en/en_US/lessac/low/en_US-lessac-low.onnx",
        "hi": "hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx",
        "mr": None,
    }
    # Check dynamically if any mr/mr_IN voice exists in rhasspy/piper-voices
    mr_onnx = sorted(f for f in all_files if f.startswith("mr/") and f.endswith(".onnx"))
    if mr_onnx:
        candidates["mr"] = mr_onnx[0]

    report: dict[str, dict[str, object]] = {}
    for lang, onnx_rel in candidates.items():
        if not onnx_rel or onnx_rel not in all_files:
            report[lang] = {"available": False, "reason": "no_native_piper_voice_in_repo"}
            continue
        json_rel = f"{onnx_rel}.json"
        if json_rel not in all_files:
            report[lang] = {"available": False, "reason": "missing_voice_config"}
            continue

        lang_dir = PIPER_DIR / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        for rel, local_name in ((onnx_rel, "voice.onnx"), (json_rel, "voice.onnx.json")):
            dest = lang_dir / local_name
            if not dest.is_file() or dest.stat().st_size == 0:
                cached = Path(hf_hub_download("rhasspy/piper-voices", filename=rel))
                shutil.copy2(cached, dest)
        report[lang] = {
            "available": True,
            "hf_file": onnx_rel,
            "onnx_mb": round((lang_dir / "voice.onnx").stat().st_size / (1024 * 1024), 2),
        }
    return report


def download_whisper_tiny() -> dict[str, object]:
    from faster_whisper import WhisperModel

    WHISPER_DIR.mkdir(parents=True, exist_ok=True)
    # Download quantized int8 CTranslate2 Whisper tiny into local download_root
    _ = WhisperModel("tiny", device="cpu", compute_type="int8", download_root=str(WHISPER_DIR))
    total_bytes = sum(p.stat().st_size for p in WHISPER_DIR.rglob("*") if p.is_file())
    return {
        "model": "tiny",
        "compute_type": "int8",
        "size_mb": round(total_bytes / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    piper_rep = download_piper_voices()
    whisper_rep = download_whisper_tiny()
    out = {"piper": piper_rep, "whisper": whisper_rep}
    meta_path = REPO_ROOT / "models" / "voice" / "voice_models_manifest.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
