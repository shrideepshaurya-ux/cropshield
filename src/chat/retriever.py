"""Hybrid BM25 + quantized ONNX multilingual embedding retriever with context preference."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.chat.embedder import MultilingualEmbedder

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u0900-\u097F]+", re.IGNORECASE)

# Deterministic bilingual query-token expansion (never adds facts or doses)
_HINGLISH_ALIASES: dict[str, tuple[str, ...]] = {
    "tamatar": ("tomato", "टमाटर", "टोमॅटो"),
    "tamatr": ("tomato",),
    "tomato": ("tomato", "टमाटर", "टोमॅटो"),
    "angoor": ("grape", "अंगूर", "द्राक्षे"),
    "angur": ("grape", "अंगूर", "द्राक्षे"),
    "draksha": ("grape", "द्राक्षे"),
    "grape": ("grape", "अंगूर", "द्राक्षे"),
    "ageti": ("early", "blight", "अगेती"),
    "pacheti": ("late", "blight", "पछेती"),
    "jhulsa": ("blight", "झुलसा", "करपा"),
    "karpa": ("blight", "करपा"),
    "dhabba": ("spot", "blight", "धब्बा", "ठिपके"),
    "thipke": ("spot", "ठिपके"),
    "makdi": ("spider", "mites", "mite", "मकड़ी"),
    "koli": ("spider", "mites", "कोळी"),
    "lal": ("spider", "mites"),
    "mite": ("mite", "mites", "acaricide", "fenazaquin", "irac", "21a"),
    "virus": ("viral", "virus", "yellow", "curl", "mosaic", "roguing", "whitefly"),
    "vishanu": ("viral", "virus", "विषाणु", "विषाणू"),
    "safed": ("whitefly", "bemisia"),
    "makkhi": ("whitefly", "bee", "मधुमक्खी"),
    "jiwanu": ("bacterial", "copper", "जीवाणु", "जिवाणू"),
    "bacterial": ("bacterial", "spot", "copper", "bactericide"),
    "barish": ("rain", "rainfastness", "delay", "बारिश", "पाऊस"),
    "paus": ("rain", "पाऊस"),
    "paani": ("rain", "water", "spray"),
    "hawa": ("wind", "drift", "हवा", "वारा"),
    "vara": ("wind", "वारा"),
    "tapman": ("temperature", "तापमान"),
    "dawa": ("dose", "active", "ingredient", "pesticide"),
    "dawai": ("dose", "active", "ingredient", "pesticide"),
    "aushadh": ("dose", "active", "ingredient", "औषध"),
    "matra": ("dose", "litre", "tank", "मात्रा", "प्रमाण"),
    "praman": ("dose", "litre", "tank", "प्रमाण"),
    "tanki": ("tank", "15", "टंकी", "टाकी"),
    "taki": ("tank", "15", "टाकी"),
    "kab": ("window", "spray", "time", "ist"),
    "samay": ("window", "spray", "time", "ist", "समय", "वेळ"),
    "vel": ("window", "spray", "time", "ist", "वेळ"),
    "madhumakhi": ("bee", "bees", "foraging", "मधुमक्खी", "मधमाशा"),
    "madhmasha": ("bee", "bees", "foraging", "मधमाशा"),
    "katayi": ("phi", "harvest", "कटाई", "कापणी"),
    "kapni": ("phi", "harvest", "कापणी"),
    "suraksha": ("ppe", "safety", "सुरक्षा", "सुरक्षितता"),
    "mancozeb": ("mancozeb", "early", "blight", "m03"),
    "azoxystrobin": ("azoxystrobin", "late", "blight", "frac"),
    "fenazaquin": ("fenazaquin", "mite", "acaricide", "irac", "21a"),
    "fluxapyroxad": ("fluxapyroxad", "pyraclostrobin", "septoria"),
    "septoria": ("septoria", "leaf", "spot"),
    "esca": ("esca", "black", "measles"),
    "black": ("black", "rot"),
    "leaf": ("leaf", "mold", "blight", "spot"),
    "healthy": ("healthy", "स्वस्थ", "निरोगी"),
    "swasth": ("healthy", "स्वस्थ"),
    "nirogi": ("healthy", "निरोगी"),
    "relay": ("relay", "pump", "interlock", "watchdog"),
    "pump": ("relay", "pump", "interlock"),
    "abstain": ("abstain", "ood", "expert", "gate", "quality"),
    "blur": ("blurry", "quality", "laplacian"),
    "onion": ("onion", "crop", "gate", "non_target"),
    "pyaj": ("onion", "प्याज"),
    "kanda": ("onion", "कांदा"),
}


def tokenize_multilingual(text: str, expand: bool = False) -> list[str]:
    """Tokenize Latin + Devanagari words plus short character trigrams for typo/Hinglish robustness."""
    raw = text.lower()
    words = _TOKEN_RE.findall(raw)
    tokens: list[str] = list(words)
    if expand:
        for w in words:
            if w in _HINGLISH_ALIASES:
                tokens.extend(_HINGLISH_ALIASES[w])
    # Add character 3-grams for words >= 4 chars (catches typos & inflections across en/hi/mr)
    for w in words:
        if len(w) >= 4:
            for i in range(len(w) - 2):
                tokens.append(f"#{w[i:i+3]}")
    return tokens


@dataclass
class RetrievedChunk:
    chunk: dict[str, Any]
    score: float
    bm25_score: float
    dense_score: float
    context_boost: float


class HybridKBRetriever:
    """BM25 + quantized ONNX dense retriever over kb/chunks.jsonl and kb/index.npz."""

    def __init__(
        self,
        kb_dir: Path,
        embed_model_dir: Path | None = None,
        lazy_embedder: bool = True,
    ) -> None:
        self.kb_dir = kb_dir
        self.embed_model_dir = embed_model_dir
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray = np.zeros((0, 384), dtype=np.float32)
        self.relevance_threshold: float = 0.42
        self.index_backend: str = "none"
        self._embedder: MultilingualEmbedder | None = None

        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[dict[str, int]] = []
        self._idf: dict[str, float] = {}
        self._avg_dl: float = 1.0

        self._load_kb()
        if not lazy_embedder:
            self._ensure_embedder()

    def _load_kb(self) -> None:
        chunks_path = self.kb_dir / "chunks.jsonl"
        index_path = self.kb_dir / "index.npz"
        meta_path = self.kb_dir / "index_meta.json"

        if chunks_path.is_file():
            self.chunks = [
                json.loads(line)
                for line in chunks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if index_path.is_file():
            npz = np.load(index_path)
            self.embeddings = np.asarray(npz["embeddings"], dtype=np.float32)
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.relevance_threshold = float(meta.get("relevance_threshold", 0.42))
            self.index_backend = str(meta.get("embedding_backend", "none"))

        self._build_bm25_index()

    def _build_bm25_index(self) -> None:
        self._doc_tokens = []
        self._doc_tf = []
        df: dict[str, int] = {}
        for ch in self.chunks:
            searchable = " ".join(
                [
                    str(ch.get("text", "")),
                    str(ch.get("disease_class", "")).replace("___", " ").replace("_", " "),
                    str(ch.get("crop", "")),
                    str(ch.get("topic", "")),
                ]
            )
            toks = tokenize_multilingual(searchable, expand=False)
            self._doc_tokens.append(toks)
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            self._doc_tf.append(tf)
            for tok in tf:
                df[tok] = df.get(tok, 0) + 1

        n_docs = max(len(self.chunks), 1)
        self._avg_dl = sum(len(t) for t in self._doc_tokens) / n_docs
        self._idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def _ensure_embedder(self) -> MultilingualEmbedder:
        if self._embedder is None:
            self._embedder = MultilingualEmbedder(self.embed_model_dir)
        return self._embedder

    @property
    def dense_backend(self) -> str:
        if self._embedder is not None:
            return self._embedder.backend
        return self.index_backend

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        if not query_tokens or not self.chunks:
            return scores
        q_unique = set(query_tokens)
        for i, tf in enumerate(self._doc_tf):
            dl = max(len(self._doc_tokens[i]), 1)
            denom_norm = k1 * (1.0 - b + b * (dl / max(self._avg_dl, 1.0)))
            s = 0.0
            for tok in q_unique:
                f = tf.get(tok, 0)
                if f == 0:
                    continue
                idf = self._idf.get(tok, 0.0)
                s += idf * (f * (k1 + 1.0)) / (f + denom_norm)
            scores[i] = s
        return scores

    def retrieve(
        self,
        query: str,
        lang: str = "en",
        top_k: int = 4,
        context: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks combining BM25 + quantized ONNX dense cosine + structured context preference."""
        if not self.chunks or not query.strip():
            return []

        q_tokens = tokenize_multilingual(query, expand=True)
        bm25_raw = self._bm25_scores(q_tokens)
        # Saturating BM25 normalization into [0, 1] preserving low scores for off-topic queries
        bm25_norm = bm25_raw / (bm25_raw + 6.5)

        embedder = self._ensure_embedder()
        dense_raw = np.zeros(len(self.chunks), dtype=np.float64)
        use_dense = (
            self.embeddings.shape[0] == len(self.chunks)
            and self.embeddings.shape[1] == 384
            and (
                (embedder.is_onnx_ready and self.index_backend == embedder.backend)
                or (not embedder.is_onnx_ready and self.index_backend == "none")
            )
        )
        if use_dense:
            q_vec = embedder.encode_query(query).astype(np.float32)
            cos = np.clip(self.embeddings @ q_vec, -1.0, 1.0)
            # E5 cosine values cluster roughly around [0.65, 0.90]; map cleanly to [0, 1]
            if embedder.is_onnx_ready:
                dense_raw = np.clip((cos - 0.68) / 0.24, 0.0, 1.0)
            else:
                dense_raw = np.clip(cos, 0.0, 1.0)

        # Structured session context ONLY prefers matching chunks (never adds facts not in KB)
        ctx = context or {}
        ctx_crop = str(ctx.get("crop") or "").strip().lower()
        ctx_disease = str(ctx.get("disease_class") or "").strip()
        q_low = query.lower()
        q_names_other_disease = any(
            kw in q_low
            for kw in (
                "early blight",
                "late blight",
                "septoria",
                "bacterial",
                "leaf mold",
                "spider mite",
                "target spot",
                "yellow leaf curl",
                "mosaic",
                "black rot",
                "esca",
                "isariopsis",
            )
        )

        results: list[RetrievedChunk] = []
        for idx, ch in enumerate(self.chunks):
            b_sc = float(bm25_norm[idx])
            d_sc = float(dense_raw[idx]) if use_dense else b_sc
            base = (0.45 * b_sc + 0.55 * d_sc) if use_dense else b_sc

            boost = 0.0
            if ch.get("language") == lang:
                boost += 0.04
            if ctx_disease and not q_names_other_disease and ch.get("disease_class") == ctx_disease:
                boost += 0.08
            elif ctx_crop and ch.get("crop") == ctx_crop and not q_names_other_disease:
                boost += 0.03

            total = base + (boost if base >= 0.18 else 0.0)
            results.append(
                RetrievedChunk(
                    chunk=ch,
                    score=round(float(total), 4),
                    bm25_score=round(b_sc, 4),
                    dense_score=round(d_sc, 4),
                    context_boost=round(boost if base >= 0.18 else 0.0, 4),
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
