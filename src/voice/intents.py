"""Phase 6C: Voice intent matcher & read-only handler matched before general chatbot retrieval."""

from __future__ import annotations

import re
from typing import Any

from src.i18n.catalog import normalize_lang, t
from src.voice.summary import build_spoken_summary

_INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "stop",
        re.compile(
            r"^\s*(?:stop|quiet|cancel|shut\s*up|रुको|बंद\s*करो|थांबा|बंद\s*करा)\s*[.!?।]*\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "slower",
        re.compile(
            r"\b(?:slower|speak\s*slow(?:ly)?|slow\s*down)\b|(?:धीरे\s*बोलो|धीमे\s*बोलो|हळू\s*बोला|सावकाश\s*सांगा)",
            re.IGNORECASE,
        ),
    ),
    (
        "repeat",
        re.compile(
            r"\b(?:repeat(?:\s+that)?|say\s+again)\b|(?:फिर\s*से\s*(?:बोलो|बताओ)|दोबारा\s*(?:बोलो|सुनाओ)|पुन्हा\s*(?:सांगा|बोला))",
            re.IGNORECASE,
        ),
    ),
    (
        "tell_me_more",
        re.compile(
            r"\b(?:tell\s+me\s+more|more\s+details?|full\s+details?)\b|(?:और\s*बताओ|विस्तार\s*से|आणखी\s*सांगा|सविस्तर\s*सांगा)",
            re.IGNORECASE,
        ),
    ),
    (
        "when_to_spray",
        re.compile(
            r"\b(?:when\s+(?:should\s+i|can\s+i|to)\s+spray|best\s+(?:spray\s+)?(?:time|window))\b|"
            r"(?:कब\s*(?:छिड़काव|स्प्रे)\s*कर|छिड़काव\s*का\s*समय|कधी\s*फवारणी\s*करावी|फवारणीची\s*वेळ)",
            re.IGNORECASE,
        ),
    ),
    (
        "is_it_safe",
        re.compile(
            r"\b(?:is\s+it\s+safe|safety\s+rules?|safe\s+to\s+spray)\b|"
            r"(?:क्या\s*(?:यह\s*)?सुरक्षित\s*है|सुरक्षा\s*नियम|हे\s*सुरक्षित\s*आहे\s*का|सुरक्षा\s*माहिती)",
            re.IGNORECASE,
        ),
    ),
    (
        "what_should_i_do",
        re.compile(
            r"\b(?:what\s+should\s+i\s+do|what\s+to\s+do|next\s+step)\b|"
            r"(?:मुझे\s*क्या\s*करना\s*चाहिए|अब\s*क्या\s*करूं|मी\s*काय\s*करू|पुढे\s*काय\s*करावे)",
            re.IGNORECASE,
        ),
    ),
    (
        "what_is_result",
        re.compile(
            r"\b(?:what\s+is\s+(?:the\s+)?result|what\s+did\s+(?:you|it)\s+find)\b|"
            r"(?:नतीजा\s*क्या\s*है|परिणाम\s*क्या\s*है|क्या\s*मिला|निकाल\s*काय\s*आहे|काय\s*आढळले)",
            re.IGNORECASE,
        ),
    ),
)


def match_voice_intent(text: str) -> str | None:
    """Return canonical voice intent name or None if question should route to grounded chatbot."""
    q = str(text or "").strip()
    if not q:
        return None
    for intent_name, pat in _INTENT_PATTERNS:
        if pat.search(q):
            return intent_name
    return None


def handle_voice_intent(
    intent: str,
    scan_result: Any | None,
    lang: str = "en",
    last_spoken_text: str = "",
) -> dict[str, Any]:
    """Execute one of the 8 fixed voice intents cleanly in read-only mode."""
    code = normalize_lang(lang)
    if intent == "stop":
        return {"intent": intent, "text": t("voice.stopped_msg", code), "action": "stop", "speed": 1.0}
    if intent == "slower":
        txt = last_spoken_text or build_spoken_summary(scan_result, lang=code, variant="brief")["text"]
        return {"intent": intent, "text": txt, "action": "play", "speed": 0.78}
    if intent == "repeat":
        txt = last_spoken_text or build_spoken_summary(scan_result, lang=code, variant="brief")["text"]
        return {"intent": intent, "text": txt, "action": "play", "speed": 1.0}
    if intent == "tell_me_more":
        s = build_spoken_summary(scan_result, lang=code, variant="full")
        return {"intent": intent, "text": s["text"], "action": "play", "speed": 1.0}
    if intent in ("what_is_result", "what_should_i_do"):
        s = build_spoken_summary(scan_result, lang=code, variant="brief")
        return {"intent": intent, "text": s["text"], "action": "play", "speed": 1.0}
    if intent == "when_to_spray":
        s = build_spoken_summary(scan_result, lang=code, variant="brief")
        if scan_result is None or getattr(scan_result, "weather", None) is None:
            txt = f"{t('voice.window_check_weather', code)} {t('voice.closing_disclaimer', code)}"
        else:
            wx = scan_result.weather
            sched = getattr(wx, "spray_schedule", None)
            if sched and getattr(sched, "windows", None):
                from src.voice.summary import _spoken_window_str

                txt = f"{_spoken_window_str(sched, code)} {s['sections']['safety']} {s['sections']['disclaimer']}"
            else:
                txt = f"{t('voice.do_delay_weather', code)} {s['sections']['safety']} {s['sections']['disclaimer']}"
        return {"intent": intent, "text": txt, "action": "play", "speed": 1.0}
    if intent == "is_it_safe":
        s = build_spoken_summary(scan_result, lang=code, variant="brief")
        txt = f"{s['sections']['action']} {s['sections']['safety']} {s['sections']['disclaimer']}"
        return {"intent": intent, "text": txt, "action": "play", "speed": 1.0}

    s = build_spoken_summary(scan_result, lang=code, variant="brief")
    return {"intent": intent, "text": s["text"], "action": "play", "speed": 1.0}
