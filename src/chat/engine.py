"""Grounded CropShield Chatbot Engine (Extractive Default + Optional Verified LLM)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import requests

from src.chat.guardrails import (
    MAX_QUERIES_PER_SESSION,
    build_pipeline_explanation,
    check_guardrail_intent,
    sanitize_user_query,
)
from src.chat.kb_builder import build_kb_and_index
from src.chat.retriever import HybridKBRetriever, RetrievedChunk
from src.chat.verifier import verify_llm_grounded_answer
from src.config.features import get_feature_flags
from src.decision.policy import ACTION_INTERVENE
from src.i18n.catalog import localize_action, localize_class, normalize_lang, t

REPO_ROOT = Path(__file__).resolve().parents[2]

_DOSE_QUERY_RE = re.compile(
    r"\b(dose|dosage|quantity|spray|chemical|pesticide|fungicide|medicine|ml|gram|tank)\b|"
    r"(मात्रा|खुराक|दवा|छिड़काव|रासायनिक|फवारणी|औषध|प्रमाण)",
    re.IGNORECASE,
)

_SCAN_REFERENTIAL_RE = re.compile(
    r"\b(this\s+(?:leaf|scan|plant|photo|crop|result)|my\s+(?:leaf|scan|plant|photo|crop)|what\s+should\s+i\s+(?:spray|do))\b|"
    r"(इस\s*(?:पत्ती|फोटो|परिणाम)|क्या\s*छिड़क|या\s*(?:पानावर|फोटोवर)|काय\s*फवारू)",
    re.IGNORECASE,
)

_MITE_QUERY_RE = re.compile(r"\b(mite|mites|spider\s*mite)\b|मकड़ी|माइट|कोळी", re.IGNORECASE)
_VIRAL_QUERY_RE = re.compile(r"\b(virus|viral|curl|mosaic)\b|विषाणु|विषाणू", re.IGNORECASE)
_FUNGICIDE_WORD_RE = re.compile(r"\bfungicide\b|कवकनाशी|बुरशीनाशक", re.IGNORECASE)


def _read_llm_api_key() -> tuple[str | None, str]:
    """Read optional LLM API key strictly from environment or st.secrets (zero hardcoded keys)."""
    for env_name, provider in (("OPENAI_API_KEY", "openai"), ("GEMINI_API_KEY", "gemini")):
        val = os.environ.get(env_name)
        if val:
            return val.strip(), provider
    try:
        import streamlit as st  # type: ignore

        for sec_name, provider in (("OPENAI_API_KEY", "openai"), ("GEMINI_API_KEY", "gemini")):
            if sec_name in st.secrets and st.secrets[sec_name]:
                return str(st.secrets[sec_name]).strip(), provider
    except Exception:
        pass
    return None, "none"


def _extract_context_dict(scan_result: Any | None) -> dict[str, Any]:
    if scan_result is None:
        return {}
    crop_res = getattr(scan_result, "crop_result", None)
    preds = list(getattr(scan_result, "top_predictions", []) or [])
    decision = getattr(scan_result, "decision", None)
    weather = getattr(scan_result, "weather", None)
    abstained = bool(getattr(decision, "abstained", False)) if decision else True
    top_cls = str(preds[0]["class_name"]) if (preds and not abstained) else ""
    crop_name = str(crop_res.name).lower() if crop_res else (top_cls.split("___")[0].lower() if "___" in top_cls else "")
    return {
        "crop": crop_name,
        "disease_class": top_cls,
        "final_action": getattr(decision, "action", "") if decision else "",
        "abstained": abstained,
        "weather_status": getattr(weather, "status", "unknown") if weather else "unknown",
    }


def _scan_blocks_chemical(scan_result: Any | None) -> bool:
    """Global Safety Rule 1: true when an active scan exists and does NOT permit chemical spray."""
    if scan_result is None:
        return False
    quality = getattr(scan_result, "quality", None)
    crop_res = getattr(scan_result, "crop_result", None)
    decision = getattr(scan_result, "decision", None)
    advisory = dict(getattr(scan_result, "advisory", {}) or {})
    preds = list(getattr(scan_result, "top_predictions", []) or [])

    if quality is not None and not quality.passed:
        return True
    if crop_res is not None and not crop_res.supported:
        return True
    if decision is None or decision.abstained or decision.action != ACTION_INTERVENE:
        return True
    if not preds or str(preds[0].get("class_name", "")).lower().endswith("___healthy"):
        return True
    return not bool(advisory.get("chemical_advice_allowed", False))


class CropShieldChatEngine:
    """Read-only grounded QA chatbot over CropShield's verified knowledge base."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        lazy_embedder: bool = True,
        auto_build_kb: bool = True,
    ) -> None:
        self.repo_root = repo_root
        self.kb_dir = repo_root / "kb"
        self.embed_dir = repo_root / "models" / "chat" / "multilingual_e5_small_int8"
        if auto_build_kb and not (self.kb_dir / "chunks.jsonl").is_file():
            build_kb_and_index(repo_root=self.repo_root, kb_dir=self.kb_dir)
        self.retriever = HybridKBRetriever(
            kb_dir=self.kb_dir,
            embed_model_dir=self.embed_dir,
            lazy_embedder=lazy_embedder,
        )
        self._answer_counter = 0

    def _next_answer_id(self) -> str:
        self._answer_counter += 1
        return f"ans_{self._answer_counter:04d}"

    def answer(
        self,
        raw_query: str,
        lang: str = "en",
        scan_result: Any | None = None,
        session_query_count: int = 0,
        use_llm_override: bool | None = None,
    ) -> dict[str, Any]:
        """Return grounded response dict with sources, dates, confidence label, and disclaimer."""
        code = normalize_lang(lang)
        ans_id = self._next_answer_id()
        disclaimer = t("legal.disclaimer", code)

        if session_query_count >= MAX_QUERIES_PER_SESSION:
            return {
                "answer_id": ans_id,
                "query": sanitize_user_query(raw_query),
                "answer": t("chat.rate_limited", code, limit=MAX_QUERIES_PER_SESSION),
                "mode": "rate_limited",
                "refusal_type": "rate_limit",
                "confidence_label": "limited",
                "sources": [],
                "chunk_ids": [],
                "disclaimer": disclaimer,
                "top_score": 0.0,
            }

        query = sanitize_user_query(raw_query)

        # 1. Fixed safety refusals & pipeline reason explanations
        guard = check_guardrail_intent(query, lang=code, scan_result=scan_result)
        if guard is not None:
            return {
                "answer_id": ans_id,
                "query": query,
                "answer": f"{guard['answer']}\n\n{disclaimer}",
                "mode": "guardrail",
                "refusal_type": guard["refusal_type"],
                "confidence_label": guard["confidence_label"],
                "sources": guard.get("sources", []),
                "chunk_ids": [],
                "disclaimer": disclaimer,
                "top_score": 1.0,
            }

        # 2. Global Rule 1 protection on active non-intervention scans
        if scan_result is not None and _scan_blocks_chemical(scan_result) and (
            _SCAN_REFERENTIAL_RE.search(query) or _DOSE_QUERY_RE.search(query)
        ):
            # If user is asking about their healthy / abstained / delayed / rejected scan,
            # explain from actual pipeline reasons + safe non-chemical KB chunk (NO doses!)
            exp = build_pipeline_explanation(scan_result, lang=code)
            return {
                "answer_id": ans_id,
                "query": query,
                "answer": f"{exp['answer']}\n\n{disclaimer}",
                "mode": "scan_gate_safe",
                "refusal_type": "scan_chemical_withheld",
                "confidence_label": "high",
                "sources": [],
                "chunk_ids": [],
                "disclaimer": disclaimer,
                "top_score": 1.0,
            }

        # 3. Hybrid BM25 + Quantized ONNX Dense Retrieval
        ctx = _extract_context_dict(scan_result)
        retrieval_query = query
        if (
            ctx.get("disease_class")
            and not ctx.get("abstained")
            and _SCAN_REFERENTIAL_RE.search(query)
        ):
            d_hint = str(ctx["disease_class"]).replace("___", " ").replace("_", " ")
            retrieval_query = f"{query} {d_hint}"
        hits = self.retriever.retrieve(retrieval_query, lang=code, top_k=4, context=ctx)
        top_score = hits[0].score if hits else 0.0

        # Relevance threshold check
        if not hits or top_score < self.retriever.relevance_threshold:
            return {
                "answer_id": ans_id,
                "query": query,
                "answer": f"{t('chat.no_verified_answer', code)}\n\n{disclaimer}",
                "mode": "below_threshold",
                "refusal_type": "no_verified_answer",
                "confidence_label": "no_verified_answer",
                "sources": [],
                "chunk_ids": [],
                "disclaimer": disclaimer,
                "top_score": round(top_score, 4),
            }

        # Filter chunks coherently: prefer primary chunk + compatible topic chunks above floor
        floor = max(self.retriever.relevance_threshold * 0.85, top_score - 0.14)
        selected: list[RetrievedChunk] = [hits[0]]
        for h in hits[1:]:
            if len(selected) >= 2:
                break
            if h.score >= floor and (
                h.chunk.get("disease_class") == hits[0].chunk.get("disease_class")
                or h.chunk.get("topic") == hits[0].chunk.get("topic")
            ):
                selected.append(h)

        # Prevent cross-contaminating mite/viral answers with fungicide sentences from other hits
        if _MITE_QUERY_RE.search(query) or hits[0].chunk.get("disease_class") == "Tomato___Spider_mites Two-spotted_spider_mite":
            selected = [h for h in selected if not _FUNGICIDE_WORD_RE.search(h.chunk.get("text", ""))] or [hits[0]]
        if _VIRAL_QUERY_RE.search(query) or "virus" in str(hits[0].chunk.get("disease_class", "")).lower():
            selected = [h for h in selected if h.chunk.get("disease_class") == hits[0].chunk.get("disease_class")] or [hits[0]]

        # 4. Build deterministic Extractive answer
        extractive_text = self._build_extractive_answer(selected, code, scan_result=scan_result)
        final_text = extractive_text
        mode = "extractive"
        verifier_note = None

        # 5. Optional LLM mode behind CHAT_LLM_ENABLED (default false) + Verifier fallback
        flags = get_feature_flags(self.repo_root / "configs" / "features.yaml")
        llm_enabled = flags.CHAT_LLM_ENABLED if use_llm_override is None else bool(use_llm_override)
        if llm_enabled:
            llm_candidate = self._try_llm_grounded(query, selected, code)
            if llm_candidate:
                ok, reason = verify_llm_grounded_answer(
                    llm_candidate, [s.chunk for s in selected]
                )
                if ok:
                    final_text = llm_candidate
                    mode = "llm_verified"
                else:
                    verifier_note = reason
                    mode = "extractive_verifier_fallback"

        conf_label = "high" if top_score >= self.retriever.relevance_threshold + 0.10 else "limited"
        sources = self._dedupe_sources(selected)

        return {
            "answer_id": ans_id,
            "query": query,
            "answer": f"{final_text}\n\n{disclaimer}",
            "mode": mode,
            "verifier_note": verifier_note,
            "refusal_type": None,
            "confidence_label": conf_label,
            "sources": sources,
            "chunk_ids": [s.chunk["id"] for s in selected],
            "disclaimer": disclaimer,
            "top_score": round(top_score, 4),
        }

    def _build_extractive_answer(
        self,
        selected: list[RetrievedChunk],
        lang: str,
        scan_result: Any | None = None,
    ) -> str:
        lines: list[str] = []
        blocked_scan = scan_result is not None and _scan_blocks_chemical(scan_result)
        for item in selected:
            ch = item.chunk
            txt = str(ch.get("text", "")).strip()
            # Extra defense-in-depth: if active scan blocks chemical advice and chunk has a dose,
            # withhold numeric dose line and instruct non-chemical/policy reason instead.
            if blocked_scan and ch.get("has_dose"):
                cls_id = str(ch.get("disease_class", ""))
                cls_disp = localize_class(cls_id, lang)
                non_chem = t(f"adv_row.{cls_id}.non_chemical", lang)
                lines.append(f"{cls_disp}: {t('adv.dose_withheld_action', lang)} {non_chem}")
            else:
                lines.append(txt)
        return "\n".join(lines)

    @staticmethod
    def _dedupe_sources(selected: list[RetrievedChunk]) -> list[dict[str, str]]:
        seen: set[tuple[str, str]] = set()
        out: list[dict[str, str]] = []
        for item in selected:
            ch = item.chunk
            title = str(ch.get("source_title", ""))
            url = str(ch.get("source_url", ""))
            key = (title, url)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "chunk_id": str(ch.get("id", "")),
                    "source_title": title,
                    "source_url": url,
                    "last_verified_date": str(ch.get("last_verified_date", "")),
                    "status": str(ch.get("status", "")),
                }
            )
        return out

    def _try_llm_grounded(
        self,
        query: str,
        selected: list[RetrievedChunk],
        lang: str,
    ) -> str | None:
        """Optional hosted LLM completion seeing ONLY retrieved chunks; fails safely to None."""
        api_key, provider = _read_llm_api_key()
        if not api_key:
            return None

        context_block = "\n".join(
            f"[{s.chunk['id']}] ({s.chunk['status']}) {s.chunk['text']}"
            for s in selected
        )
        sys_msg = (
            "You are CropShield's read-only grounded assistant. Answer strictly using ONLY the facts "
            "and numbers inside the provided chunks. Cite chunk IDs in square brackets like [id]. "
            "Never invent doses, numbers, ingredients, or brand names. Respond in language code: " + lang
        )
        user_msg = f"Chunks:\n{context_block}\n\nQuestion: {query}"

        try:
            if provider == "openai":
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": os.environ.get("CROPSHIELD_CHAT_MODEL", "gpt-4o-mini"),
                        "temperature": 0.0,
                        "max_tokens": 220,
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_msg},
                        ],
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            if provider == "gemini":
                model = os.environ.get("CROPSHIELD_CHAT_MODEL", "gemini-2.0-flash")
                resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                    json={
                        "contents": [{"parts": [{"text": f"{sys_msg}\n\n{user_msg}"}]}],
                        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 220},
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return None
        return None
