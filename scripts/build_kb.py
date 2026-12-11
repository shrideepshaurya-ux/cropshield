"""Build kb/chunks.jsonl, kb/index.npz, and kb/index_meta.json for Ask CropShield."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chat.kb_builder import build_kb_and_index


def main() -> None:
    meta = build_kb_and_index(repo_root=REPO_ROOT)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
