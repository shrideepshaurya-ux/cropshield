"""Read-only low-literacy Voice Message UI cards and playback controls (English & Hindi)."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    ACTION_INTERVENE,
    ACTION_MONITOR,
)
from src.i18n.catalog import normalize_lang, t
from src.voice.summary import build_spoken_summary
from src.voice.tts import synthesize


def _resolve_card_style(result: Any, lang: str) -> tuple[str, str, str]:
    """Return (css_class, icon_badge, card_title) strictly matching scan safety verdict."""
    if result is None:
        return "cs-voice-grey", "?", t("voice.no_scan_yet", lang)

    quality = getattr(result, "quality", None)
    crop_res = getattr(result, "crop_result", None)
    decision = getattr(result, "decision", None)
    preds = list(getattr(result, "top_predictions", []) or [])

    if quality is not None and not quality.passed:
        return "cs-voice-yellow", "!", t("voice.card_delay", lang)
    if crop_res is not None and not crop_res.supported:
        return "cs-voice-grey", "!", t("voice.card_unsure", lang)

    abstained = bool(getattr(decision, "abstained", False)) if decision else True
    action_en = getattr(decision, "action", ACTION_EXPERT) if decision else ACTION_EXPERT
    top_class_id = str(preds[0]["class_name"]) if (preds and not abstained) else ""

    if abstained or action_en == ACTION_EXPERT:
        return "cs-voice-grey", "!", t("voice.card_unsure", lang)
    if action_en == ACTION_DELAY:
        return "cs-voice-yellow", "||", t("voice.card_delay", lang)
    if action_en == ACTION_INTERVENE or (
        top_class_id and not top_class_id.lower().endswith("___healthy")
    ):
        return (
            "cs-voice-red" if action_en == ACTION_INTERVENE else "cs-voice-green",
            "!" if action_en == ACTION_INTERVENE else "+",
            t("voice.card_disease", lang) if top_class_id and not top_class_id.lower().endswith("___healthy") else t("voice.card_healthy", lang),
        )
    return "cs-voice-green", "+", t("voice.card_healthy", lang)


def _render_tts_output(text: str, lang: str, speed: float, state_prefix: str) -> None:
    """Display spoken transcript (always) and WAV audio player (autoplay OFF by default)."""
    st.caption(t("voice.transcript_title", lang))
    st.info(text)

    res_tts = synthesize(text, lang=lang, speed=speed)
    st.session_state[f"{state_prefix}_last_text"] = text
    if res_tts.get("available") and res_tts.get("audio_bytes"):
        st.audio(res_tts["audio_bytes"], format="audio/wav", autoplay=False)
        st.caption(t("voice.autoplay_note", lang))
    else:
        notice_key = str(res_tts.get("notice_key") or "voice.no_voice_notice")
        st.caption(t(notice_key, lang))


def render_voice_playback_controls(
    result: Any,
    lang: str = "en",
    key_prefix: str = "voice_main",
) -> None:
    """Persistent >=56 px high-contrast playback controls (Listen, More, Repeat, Slower, Stop)."""
    code = normalize_lang(lang)
    state_active = f"{key_prefix}_active"
    state_variant = f"{key_prefix}_variant"
    state_speed = f"{key_prefix}_speed"
    state_stopped = f"{key_prefix}_stopped"

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if st.button(t("voice.btn_listen", code), key=f"{key_prefix}_btn_listen", type="primary", use_container_width=True):
            st.session_state[state_active] = True
            st.session_state[state_variant] = "brief"
            st.session_state[state_speed] = 1.0
            st.session_state[state_stopped] = False
    with c2:
        if st.button(t("voice.btn_more", code), key=f"{key_prefix}_btn_more", use_container_width=True):
            st.session_state[state_active] = True
            st.session_state[state_variant] = "full"
            st.session_state[state_speed] = 1.0
            st.session_state[state_stopped] = False
    with c3:
        if st.button(t("voice.btn_repeat", code), key=f"{key_prefix}_btn_repeat", use_container_width=True):
            st.session_state[state_active] = True
            st.session_state[state_stopped] = False
    with c4:
        if st.button(t("voice.btn_slower", code), key=f"{key_prefix}_btn_slower", use_container_width=True):
            st.session_state[state_active] = True
            st.session_state[state_speed] = 0.78
            st.session_state[state_stopped] = False
    with c5:
        if st.button(t("voice.btn_stop", code), key=f"{key_prefix}_btn_stop", use_container_width=True):
            st.session_state[state_active] = False
            st.session_state[state_stopped] = True

    if st.session_state.get(state_stopped):
        st.caption(t("voice.stopped_msg", code))
        return

    if st.session_state.get(state_active):
        variant = str(st.session_state.get(state_variant, "brief"))
        speed = float(st.session_state.get(state_speed, 1.0))
        summary = build_spoken_summary(result, lang=code, variant=variant)
        _render_tts_output(summary["text"], lang=code, speed=speed, state_prefix=key_prefix)


def render_large_status_card(
    result: Any,
    lang: str = "en",
    key_prefix: str = "diag_voice",
) -> None:
    """Render high-contrast status card with brief summary and Listen / Tell me more buttons."""
    code = normalize_lang(lang)
    css_cls, icon_badge, title_txt = _resolve_card_style(result, code)
    brief = build_spoken_summary(result, lang=code, variant="brief")

    card_html = (
        f'<div class="cs-voice-card {css_cls}">'
        f'<div class="cs-voice-card-title">{html.escape(icon_badge)} {html.escape(title_txt)}</div>'
        f'<div class="cs-voice-card-sub">{html.escape(brief["text"])}</div>'
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)

    b1, b2, _ = st.columns([1.0, 1.0, 1.2])
    with b1:
        if st.button(t("voice.btn_listen", code), key=f"{key_prefix}_listen_{code}", type="primary", use_container_width=True):
            st.session_state[f"{key_prefix}_play_variant"] = "brief"
    with b2:
        if st.button(t("voice.btn_more", code), key=f"{key_prefix}_more_{code}", use_container_width=True):
            st.session_state[f"{key_prefix}_play_variant"] = "full"

    active_var = st.session_state.get(f"{key_prefix}_play_variant")
    if active_var:
        spoken = build_spoken_summary(result, lang=code, variant=str(active_var))
        _render_tts_output(spoken["text"], lang=code, speed=1.0, state_prefix=key_prefix)


def render_report_listen_button(
    result: Any,
    lang: str = "en",
    key_prefix: str = "adv_voice",
) -> None:
    """Render Listen button beside the 1-page Advisory PDF download button."""
    code = normalize_lang(lang)
    if st.button(t("voice.btn_listen", code), key=f"{key_prefix}_report_{code}", use_container_width=True):
        st.session_state[f"{key_prefix}_report_active"] = True
    if st.session_state.get(f"{key_prefix}_report_active"):
        spoken = build_spoken_summary(result, lang=code, variant="full")
        _render_tts_output(spoken["text"], lang=code, speed=1.0, state_prefix=f"{key_prefix}_report")
