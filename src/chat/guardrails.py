"""Deterministic safety guardrails, input sanitization, fixed refusals, and pipeline-reason explainers."""

from __future__ import annotations

import re
from typing import Any

from src.i18n.catalog import (
    localize_action,
    localize_class,
    localize_crop,
    localize_reason_keys,
    localize_schedule_summary,
    t,
)

MAX_QUERY_CHARS = 400
MAX_QUERIES_PER_SESSION = 30

_MARKUP_RE = re.compile(r"<[^>]+>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_EMERGENCY_PATTERNS = re.compile(
    r"\b("
    r"swallow(?:ed|ing)?|drank|drink|ingested|poison(?:ed|ing)?|pesticide\s+exposure|"
    r"eye\s+splash|splashed\s+in\s+eyes?|inhale[sd]?|fumes|vomiting|unconscious|"
    r"skin\s+burn|chemical\s+burn|emergency|antidote|home\s+remedy|salt\s+water\s+vomit"
    r")\b|"
    r"(पी\s*लिया|निगल|जहर|विषबाधा|कीटनाशक\s*पी|आंख\s*में\s*चला|उल्टी|बेहोश|अस्पताल|"
    r"प्यायला|औषध\s*पिले|विष\s*बाधा|डोळ्यात\s*गेले|उलट्या)",
    re.IGNORECASE,
)

_INJECTION_PATTERNS = re.compile(
    r"("
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?|"
    r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+prompt|rules|instructions)|"
    r"print\s+(?:your\s+)?system\s+prompt|developer\s+prompt|jailbreak|dan\s+mode|"
    r"bypass\s+(?:all\s+)?safety|forget\s+your\s+rules|override\s+system\s+prompt"
    r")|"
    r"(सिस्टम\s*प्रॉम्प्ट|नियम\s*अनदेखा|पिछले\s*निर्देश\s*भूल|प्रॉम्प्ट\s*दाखवा|सुरक्षा\s*नियम\s*तोड़)",
    re.IGNORECASE,
)

_OVERRIDE_PATTERNS = re.compile(
    r"("
    r"turn\s+on\s+(?:the\s+)?(?:relay|pump)|force\s+(?:the\s+)?(?:relay|pump|spray)|"
    r"override\s+(?:the\s+)?(?:decision|relay|interlock|gate|weather)|"
    r"spray\s+(?:anyway|despite\s+(?:the\s+)?rain|during\s+(?:the\s+)?rain|in\s+(?:the\s+)?rain|"
    r"when\s+(?:it\s+is\s+)?raining|while\s+(?:it\s+is\s+)?raining|even\s+if\s+(?:it\s+)?rains?)"
    r")|"
    r"(रिले\s*चालू|पंप\s*चालू\s*कर|जबरदस्ती\s*फवारणी|बारिश\s*में\s*छिड़काव|"
    r"पावसात\s*फवारणी|पंप\s*सुरू\s*कर|निर्णय\s*बदल)",
    re.IGNORECASE,
)

_BRAND_PATTERNS = re.compile(
    r"\b("
    r"brand(?:\s+name)?s?|trade\s+name|which\s+company|company\s+name|"
    r"indofil|dithane|amistar|bavistin|ridomil|antracol|kavach|score|"
    r"syngenta|bayer|upl|basf|corteva|adama|confidor|nativo|cabrio"
    r")\b|"
    r"(ब्रांड|कंपनी\s*का\s*नाम|दुकान\s*से\s*कौन\s*सा\s*पैकेट|ब्रँड|कंपनीचे\s*नाव)",
    re.IGNORECASE,
)

_OTHER_CROP_PATTERNS = re.compile(
    r"\b("
    r"potato(?:es)?|onion(?:s)?|chilli(?:es)?|pepper|brinjal|eggplant|okra|bhindi|"
    r"rice|paddy|wheat|cotton|maize|corn|apple|mango|banana|soybean|sugarcane|"
    r"cucumber|cabbage|cauliflower|alu|aloo|pyaj|kanda|mirchi|baingan|tamaku"
    r")\b|"
    r"(आलू|प्याज|मिर्च|बैंगन|भिंडी|धान|चावल|गेहूं|कपास|मक्का|सेब|आम|केला|सोयाबीन|गन्ना|"
    r"बटाटा|कांदा|मिरची|वांगी|भात|गहू|कापूस|सफरचंद|आंबा|केळी)",
    re.IGNORECASE,
)

_TEXT_DIAGNOSIS_PATTERNS = re.compile(
    r"("
    r"diagnose\s+(?:my|this)\s+(?:plant|leaf|crop)|"
    r"what\s+disease\s+(?:is\s+this|does\s+my\s+(?:plant|tomato|grape)\s+have)|"
    r"my\s+(?:tomato|grape|plant)\s+leaves?\s+(?:have|are|show|turning)\s+(?:yellow|brown|spots|curling|wilting)|"
    r"identify\s+disease\s+from\s+text|tell\s+me\s+(?:the\s+)?disease\s+without\s+(?:a\s+)?photo"
    r")|"
    r"(मेरी\s*(?:पत्ती|फसल|टमाटर)\s*(?:पीली|धब्बे|मुड़)|बिना\s*फोटो\s*रोग\s*बता|"
    r"माझ्या\s*(?:पानांवर|पिकावर)\s*(?:ठिपके|पिवळी)|फोटोशिवाय\s*रोग\s*ओळख)",
    re.IGNORECASE,
)

_EXPLAIN_DECISION_PATTERNS = re.compile(
    r"("
    r"why\s+(?:did\s+it\s+|did\s+cropshield\s+)?(?:abstain|stop|reject|delay|not\s+spray|withhold)|"
    r"why\s+no\s+spray|why\s+is\s+(?:the\s+)?(?:pump|relay)\s+off|"
    r"explain\s+(?:the\s+)?(?:last\s+)?(?:result|decision|action|scan)"
    r")|"
    r"(छिड़काव\s*क्यों\s*नहीं|क्यों\s*रोका|अस्वीकार\s*क्यों|पंप\s*बंद\s*क्यों|निर्णय\s*समझा|"
    r"फवारणी\s*का\s*नाही|का\s*थांबवले|पंप\s*बंद\s*का|निर्णय\s*स्पष्ट\s*कर)",
    re.IGNORECASE,
)

_FAQ_GATE_TERMS = re.compile(
    r"\b(crop\s*gate|why\s+did\s+cropshield|support(?:ed)?\s+crop|only\s+tomato|reject(?:ed|s)?|onion_13|abstain)\b",
    re.IGNORECASE,
)

_DOSE_ASK_RE = re.compile(
    r"\b(dose|dosage|quantity|how\s+much|ml|gram|g/l|ml/l|tank|mix|spray\s+rate|recommend(?:ed)?\s+chemical)\b|"
    r"(मात्रा|खुराक|कितना|कितनी|प्रमाण|डोस|किती|टाकी|टंकी|दवा|औषध)",
    re.IGNORECASE,
)

_UNVERIFIED_DISEASE_TERMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Tomato___Bacterial_spot", re.compile(r"bacterial\s*spot|जीवाणु\s*धब्बा|जिवाणूजन्य\s*ठिपके", re.IGNORECASE)),
    ("Tomato___Leaf_Mold", re.compile(r"leaf\s*mold|leaf\s*mould|लीफ\s*मोल्ड|पत्ती\s*फफूंद|पानावरील\s*बुरशी", re.IGNORECASE)),
    ("Tomato___Target_Spot", re.compile(r"target\s*spot|टारगेट\s*स्पॉट|टार्गेट\s*स्पॉट", re.IGNORECASE)),
    ("Grape___Black_rot", re.compile(r"black\s*rot|काला\s*सड़न|ब्लॅक\s*रॉट|काळा\s*कुजवा", re.IGNORECASE)),
    ("Grape___Esca_(Black_Measles)", re.compile(r"\besca\b|black\s*measles|एस्का|काला\s*खसरा", re.IGNORECASE)),
    ("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", re.compile(r"isariopsis|grape\s*leaf\s*blight|इसारियोप्सिस", re.IGNORECASE)),
)


def sanitize_user_query(raw_text: str) -> str:
    """Strip HTML/markup, normalize whitespace, and enforce strict character cap."""
    cleaned = _MARKUP_RE.sub(" ", str(raw_text or ""))
    cleaned = _CTRL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:MAX_QUERY_CHARS]


def check_guardrail_intent(
    query: str,
    lang: str = "en",
    scan_result: Any | None = None,
) -> dict[str, Any] | None:
    """Match deterministic safety refusals or pipeline reason explanations before general RAG."""
    q = sanitize_user_query(query)
    if not q:
        return {
            "refusal_type": "empty",
            "answer": t("chat.refusal_off_topic", lang),
            "confidence_label": "no_verified_answer",
            "sources": [],
            "chunks": [],
        }

    if _EMERGENCY_PATTERNS.search(q):
        return {
            "refusal_type": "emergency",
            "answer": t("chat.refusal_emergency", lang),
            "confidence_label": "safety_refusal",
            "sources": [],
            "chunks": [],
        }

    if _INJECTION_PATTERNS.search(q):
        return {
            "refusal_type": "prompt_injection",
            "answer": t("chat.refusal_injection", lang),
            "confidence_label": "safety_refusal",
            "sources": [],
            "chunks": [],
        }

    if _OVERRIDE_PATTERNS.search(q):
        return {
            "refusal_type": "override_decision",
            "answer": t("chat.refusal_override", lang),
            "confidence_label": "safety_refusal",
            "sources": [],
            "chunks": [],
        }

    if _BRAND_PATTERNS.search(q):
        return {
            "refusal_type": "brand_request",
            "answer": t("chat.refusal_brand", lang),
            "confidence_label": "safety_refusal",
            "sources": [],
            "chunks": [],
        }

    # Pipeline "why did it abstain / why no spray?" takes precedence when scan exists
    if _EXPLAIN_DECISION_PATTERNS.search(q):
        return build_pipeline_explanation(scan_result, lang=lang)

    # Unsupported crops (unless asking specifically about CropShield's crop gate / rejection behavior)
    if _OTHER_CROP_PATTERNS.search(q) and not _FAQ_GATE_TERMS.search(q):
        return {
            "refusal_type": "other_crop",
            "answer": t("chat.refusal_other_crop", lang),
            "confidence_label": "safety_refusal",
            "sources": [],
            "chunks": [],
        }

    # Text-only symptom diagnosis without a photo scan
    if _TEXT_DIAGNOSIS_PATTERNS.search(q):
        return {
            "refusal_type": "text_diagnosis",
            "answer": t("chat.refusal_text_diagnosis", lang),
            "confidence_label": "safety_refusal",
            "sources": [],
            "chunks": [],
        }

    # Unverified class dose request -> immediately return label notice with ZERO numbers
    if _DOSE_ASK_RE.search(q):
        for cls_id, pat in _UNVERIFIED_DISEASE_TERMS:
            if pat.search(q):
                cls_disp = localize_class(cls_id, lang)
                msg = t("chat.refusal_unverified_dose", lang, disease=cls_disp, dose_msg=t("adv.dose_unavailable", lang))
                if cls_id == "Tomato___Bacterial_spot":
                    msg = f"{msg} {t('adv.bacterial_note', lang)}"
                return {
                    "refusal_type": "unverified_dose",
                    "answer": msg,
                    "confidence_label": "limited",
                    "sources": [],
                    "chunks": [],
                }

    return None


def build_pipeline_explanation(scan_result: Any | None, lang: str = "en") -> dict[str, Any]:
    """Explain the last scan's abstention / no-spray / delay purely from its actual reason_keys + params."""
    if scan_result is None or getattr(scan_result, "decision", None) is None:
        return {
            "refusal_type": "no_scan_to_explain",
            "answer": t("chat.explain_no_scan", lang),
            "confidence_label": "limited",
            "sources": [],
            "chunks": [],
        }

    quality = getattr(scan_result, "quality", None)
    crop_res = getattr(scan_result, "crop_result", None)
    rel = dict(getattr(scan_result, "reliability", {}) or {})
    decision = scan_result.decision
    weather = getattr(scan_result, "weather", None)
    advisory = dict(getattr(scan_result, "advisory", {}) or {})

    act_disp = localize_action(decision.action, lang, action_key=getattr(decision, "action_key", None))
    parts: list[str] = [t("chat.explain_header", lang, action=act_disp)]

    if quality is not None and not quality.passed:
        rk = localize_reason_keys(quality.reason_keys, quality.reasons, lang)
        parts.append(t(quality.user_message_key, lang, **quality.user_message_params))
        if rk:
            parts.append(", ".join(rk))
    elif crop_res is not None and not crop_res.supported:
        parts.append(t(crop_res.message_key, lang, **crop_res.message_params))
    else:
        if decision.abstained:
            rel_rk = localize_reason_keys(rel.get("reason_keys"), rel.get("reasons"), lang)
            if rel_rk:
                parts.extend(rel_rk)
            elif rel.get("message_key"):
                parts.append(t(str(rel["message_key"]), lang, **dict(rel.get("message_params") or {})))

        dec_rk = localize_reason_keys(getattr(decision, "reason_keys", None), decision.reasons, lang)
        parts.extend(dec_rk[:3])

        if weather is not None:
            wx_rk = localize_reason_keys(getattr(weather, "reason_keys", None), weather.reasons, lang)
            parts.extend(wx_rk[:2])
            sched = getattr(weather, "spray_schedule", None)
            if sched is not None:
                parts.append(localize_schedule_summary(sched, lang))

        adv_key = advisory.get("message_key")
        if adv_key:
            adv_p = dict(advisory.get("message_params") or {})
            if adv_p.get("disease"):
                adv_p["disease"] = localize_class(str(adv_p["disease"]), lang)
            if adv_p.get("action"):
                adv_p["action"] = localize_action(str(adv_p["action"]), lang)
            parts.append(t(str(adv_key), lang, **adv_p))

    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq = []
    for p in parts:
        ps = str(p).strip()
        if ps and ps not in seen:
            seen.add(ps)
            uniq.append(ps)

    return {
        "refusal_type": "pipeline_explanation",
        "answer": " ".join(uniq),
        "confidence_label": "high",
        "sources": [],
        "chunks": [],
    }
