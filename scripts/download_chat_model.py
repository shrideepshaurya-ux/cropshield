"""Download quantized INT8 ONNX multilingual-e5-small embedding model for Phase 5 retrieval."""

from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = REPO_ROOT / "models" / "chat" / "multilingual_e5_small_int8"
HF_REPO = "Xenova/multilingual-e5-small"


def download_multilingual_e5_int8(target_dir: Path = TARGET_DIR) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    files = [
        ("onnx/model_quantized.onnx", "model_quantized.onnx"),
        ("tokenizer.json", "tokenizer.json"),
        ("config.json", "config.json"),
    ]
    for hf_name, local_name in files:
        dest = target_dir / local_name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        cached = Path(hf_hub_download(repo_id=HF_REPO, filename=hf_name))
        shutil.copy2(cached, dest)
    return target_dir


if __name__ == "__main__":
    out = download_multilingual_e5_int8()
    for p in sorted(out.iterdir()):
        print(f"{p.name}: {p.stat().st_size / (1024 * 1024):.2f} MB")
