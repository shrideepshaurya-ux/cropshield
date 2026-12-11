"""Quantized ONNX multilingual embedding encoder with lightweight TF-IDF fallback."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Sequence

import numpy as np

_LOGGER = logging.getLogger("cropshield.chat.embedder")


class MultilingualEmbedder:
    """Encodes passages/queries into L2-normalized vectors using quantized E5 ONNX or lightweight fallback."""

    def __init__(self, model_dir: Path | None = None, max_length: int = 192) -> None:
        self.model_dir = model_dir
        self.max_length = int(max_length)
        self.backend = "none"
        self.dim = 0
        self._session = None
        self._tokenizer = None
        self._fallback_vocab: list[str] = []
        self._load_onnx_if_present()

    def _load_onnx_if_present(self) -> None:
        if not self.model_dir:
            return
        onnx_path = self.model_dir / "model_quantized.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        if not (onnx_path.is_file() and tok_path.is_file()):
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = False

            tok = Tokenizer.from_file(str(tok_path))
            tok.enable_truncation(max_length=self.max_length)
            tok.enable_padding(length=None)

            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = tok
            self._session = sess
            self.backend = "onnx_multilingual_e5_small_int8"
            self.dim = 384
        except Exception as exc:
            _LOGGER.warning("Could not load quantized ONNX chat embedder (%s); falling back.", exc)
            self._tokenizer = None
            self._session = None
            self.backend = "none"

    @property
    def is_onnx_ready(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def encode_passages(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Encode KB chunks (adds E5 'passage: ' prefix when ONNX E5 is active)."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        if self.is_onnx_ready:
            prefixed = [f"passage: {t}" for t in texts]
            return self._encode_onnx(prefixed, batch_size=batch_size)
        return self._encode_hashed_char_ngrams(texts)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single user query (adds E5 'query: ' prefix when ONNX E5 is active)."""
        if self.is_onnx_ready:
            return self._encode_onnx([f"query: {query}"], batch_size=1)[0]
        return self._encode_hashed_char_ngrams([query])[0]

    def _encode_onnx(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        assert self._tokenizer is not None and self._session is not None
        input_names = {i.name for i in self._session.get_inputs()}
        vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            encoded = self._tokenizer.encode_batch(batch)
            max_len = max(len(e.ids) for e in encoded)
            bs = len(encoded)
            input_ids = np.zeros((bs, max_len), dtype=np.int64)
            attn_mask = np.zeros((bs, max_len), dtype=np.int64)
            token_types = np.zeros((bs, max_len), dtype=np.int64)
            for row_idx, enc in enumerate(encoded):
                L = len(enc.ids)
                input_ids[row_idx, :L] = enc.ids
                attn_mask[row_idx, :L] = enc.attention_mask
                if getattr(enc, "type_ids", None):
                    token_types[row_idx, :L] = enc.type_ids[:L]

            feeds = {"input_ids": input_ids, "attention_mask": attn_mask}
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = token_types

            outputs = self._session.run(None, feeds)
            hidden = np.asarray(outputs[0], dtype=np.float32)  # [B, L, 384]
            mask_exp = attn_mask[:, :, None].astype(np.float32)
            summed = np.sum(hidden * mask_exp, axis=1)
            denom = np.clip(np.sum(mask_exp, axis=1), 1e-9, None)
            pooled = summed / denom
            norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            vecs.append((pooled / norms).astype(np.float32))
        return np.vstack(vecs)

    @staticmethod
    def _encode_hashed_char_ngrams(texts: Sequence[str], dim: int = 384) -> np.ndarray:
        """Deterministic offline fallback when quantized ONNX embedder files are absent."""
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            norm = re.sub(r"\s+", " ", txt.lower()).strip()
            padded = f" {norm} "
            for n in (3, 4):
                for j in range(max(0, len(padded) - n + 1)):
                    gram = padded[j : j + n]
                    h = int.from_bytes(gram.encode("utf-8", errors="ignore"), "little", signed=False)
                    out[row_idx, h % dim] += 1.0
            nrm = float(np.linalg.norm(out[row_idx]))
            if nrm > 1e-9:
                out[row_idx] /= nrm
        return out
