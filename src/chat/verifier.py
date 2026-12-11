"""Strict grounded claim & number verifier for optional LLM chatbot responses."""

from __future__ import annotations

import re
from typing import Any

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-()]+)\]")

_BANNED_BRANDS_RE = re.compile(
    r"\b(indofil|dithane|amistar|bavistin|ridomil|antracol|kavach|syngenta|bayer|upl|basf|corteva|confidor|nativo)\b",
    re.IGNORECASE,
)

# Common chemical active-ingredient tokens so verifier prevents hallucinated chemicals
_CHEMICAL_TOKENS_RE = re.compile(
    r"\b("
    r"mancozeb|azoxystrobin|fluxapyroxad|pyraclostrobin|fenazaquin|imidacloprid|"
    r"thiamethoxam|copper|chlorothalonil|tebuconazole|propiconazole|carbendazim|"
    r"metalaxyl|hexaconazole|cypermethrin|acetamiprid|abamectin|spiromesifen|"
    r"sulphur|sulfur|captan|ziram|myclobutanil|dimethomorph|cymoxanil"
    r")\b",
    re.IGNORECASE,
)


def verify_llm_grounded_answer(
    candidate_text: str,
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Verify every citation, number, and chemical name in LLM output is strictly grounded in chunks.

    Returns (is_valid, reason). Rejects any ungrounded number, chemical, brand, or missing chunk citation.
    """
    text = (candidate_text or "").strip()
    if not text:
        return False, "empty_response"

    if _BANNED_BRANDS_RE.search(text):
        return False, "brand_name_detected"

    chunk_ids = {str(ch.get("id", "")) for ch in retrieved_chunks}
    cited_ids = _CITATION_RE.findall(text)
    if not cited_ids:
        return False, "missing_chunk_citation"
    for cid in cited_ids:
        if cid not in chunk_ids:
            return False, f"unknown_chunk_citation:{cid}"

    # Verify every number in candidate appears in at least one retrieved VERIFIED chunk's text
    verified_texts = " ".join(
        str(ch.get("text", ""))
        for ch in retrieved_chunks
        if str(ch.get("status", "")) in ("VERIFIED_ROW", "VERIFIED_POLICY")
    )
    allowed_nums = set(_NUM_RE.findall(verified_texts))
    # Also allow verified numbers explicitly tracked in allowed_numbers
    for ch in retrieved_chunks:
        for num in ch.get("allowed_numbers", []) or []:
            allowed_nums.add(str(num))

    for num in _NUM_RE.findall(text):
        if num not in allowed_nums:
            return False, f"ungrounded_number:{num}"

    # Verify every chemical active ingredient mentioned exists in retrieved chunks
    all_chunk_text_low = " ".join(str(ch.get("text", "")).lower() for ch in retrieved_chunks)
    for chem in _CHEMICAL_TOKENS_RE.findall(text):
        if chem.lower() not in all_chunk_text_low:
            return False, f"ungrounded_chemical:{chem}"

    return True, "ok"
