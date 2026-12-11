"""Voice Message & Low-Literacy Farmer Assistant page (English & Hindi, read-only)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import streamlit as st

from app.components.chat_panel import get_chat_engine
from app.components.i18n import LANG_OPTIONS
from app.components.ui_helpers import render_honest_statement, render_page_header
from app.components.voice_panel import render_large_status_card, render_voice_playback_controls
from src.config.features import get_feature_flags
from src.i18n.catalog import SUPPORTED_LANGS, normalize_lang, t
from src.voice.intents import handle_voice_intent, match_voice_intent
from src.voice.stt import transcribe
from src.voice.tts import synthesize

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_scan_context_dict(last_res: Any) -> dict[str, Any] | None:
    if last_res is None or getattr(last_res, "decision", None) is None:
        return None
    cr = getattr(last_res, "crop_result", None)
    preds = list(getattr(last_res, "top_predictions", []) or [])
    abstained = bool(last_res.decision.abstained)
    wx = getattr(last_res, "weather", None)
    return {
        "crop": getattr(cr, "name", None) if cr else None,
        "disease_class": preds[0]["class_name"] if (preds and not abstained) else None,
        "final_action": last_res.decision.action,
        "abstained": abstained,
        "weather_status": getattr(wx, "status", None) if wx else None,
    }


def render_voice_assistant() -> None:
    """Render EN/HI low-literacy Voice Message card, audio playback, and confirmed mic Q&A."""
    lang = render_page_header("voice.header_title", "voice.header_sub", key_suffix="voice")
    last_res = st.session_state.get("last_result")
    flags = get_feature_flags(REPO_ROOT / "configs" / "features.yaml")

    # Large EN / HI language toggle buttons (strictly EN & HI)
    st.subheader(t("voice.lang_buttons_title", lang))
    lang_cols = st.columns(len(SUPPORTED_LANGS))
    for col, code in zip(lang_cols, SUPPORTED_LANGS):
        with col:
            is_cur = code == normalize_lang(lang)
            if st.button(
                LANG_OPTIONS[code],
                key=f"voice_lang_btn_{code}",
                type="primary" if is_cur else "secondary",
                use_container_width=True,
            ):
                if not is_cur:
                    st.session_state["ui_lang"] = code
                    try:
                        st.query_params["lang"] = code
                    except Exception:
                        pass
                    st.rerun()

    st.divider()

    # Large status card & 56px playback controls
    render_large_status_card(last_res, lang=lang, key_prefix="voice_card")
    render_voice_playback_controls(last_res, lang=lang, key_prefix="voice_ctrl")

    st.divider()

    # In-memory Microphone Recording + Echo-Back Confirmation (never auto-sends to chatbot)
    st.subheader(t("voice.btn_speak", lang))
    if not flags.STT_ENABLED:
        st.info(t("voice.stt_disabled", lang))
        render_honest_statement(lang)
        return

    if st.session_state.get("voice_recording_language") != lang:
        for key in ("voice_pending_text", "voice_last_audio_hash", "voice_stt_error_key",
                    "voice_last_answer_text", "voice_last_answer_speed"):
            st.session_state.pop(key, None)
        st.session_state["voice_recording_language"] = lang
    recorded = st.audio_input(t("voice.mic_label", lang), key=f"voice_mic_input_{lang}")
    if recorded is not None:
        raw_bytes = recorded.getvalue()
        digest = (lang, hashlib.sha256(raw_bytes).hexdigest())
        if st.session_state.get("voice_last_audio_hash") != digest:
            st.session_state["voice_last_audio_hash"] = digest
            stt_res = transcribe(raw_bytes, lang=lang)
            if stt_res.get("low_confidence") or not stt_res.get("text"):
                st.session_state["voice_pending_text"] = ""
                st.session_state["voice_stt_error_key"] = str(
                    stt_res.get("message_key") or "voice.stt_retry"
                )
            else:
                st.session_state["voice_stt_error_key"] = ""
                st.session_state["voice_pending_text"] = str(stt_res["text"])

    err_key = st.session_state.get("voice_stt_error_key", "")
    if err_key:
        st.warning(t(err_key, lang))

    pending_txt = str(st.session_state.get("voice_pending_text", "") or "").strip()
    if pending_txt:
        echo_prompt = t("voice.stt_echo_prompt", lang, text=pending_txt)
        st.info(echo_prompt)
        echo_tts = synthesize(echo_prompt, lang=lang, speed=1.0)
        if echo_tts.get("available") and echo_tts.get("audio_bytes"):
            st.audio(echo_tts["audio_bytes"], format="audio/wav", autoplay=False)

        y_col, n_col = st.columns(2)
        with y_col:
            if st.button(t("voice.btn_yes", lang), key="voice_confirm_yes", type="primary", use_container_width=True):
                matched_intent = match_voice_intent(pending_txt)
                if matched_intent:
                    last_txt = str(st.session_state.get("voice_ctrl_last_text", ""))
                    out = handle_voice_intent(matched_intent, last_res, lang=lang, last_spoken_text=last_txt)
                    ans_text = str(out.get("text", ""))
                    ans_speed = float(out.get("speed", 1.0))
                else:
                    eng = get_chat_engine()
                    scan_ctx = _build_scan_context_dict(last_res)
                    chat_out = eng.answer(
                        pending_txt,
                        lang=lang,
                        scan_context=scan_ctx,
                        scan_result=last_res,
                        session_turns=int(st.session_state.get("voice_chat_turns", 0)),
                    )
                    st.session_state["voice_chat_turns"] = int(st.session_state.get("voice_chat_turns", 0)) + 1
                    ans_text = str(chat_out.get("answer", ""))
                    ans_speed = 1.0

                st.session_state["voice_last_answer_text"] = ans_text
                st.session_state["voice_last_answer_speed"] = ans_speed
                st.session_state["voice_pending_text"] = ""
        with n_col:
            if st.button(t("voice.btn_no", lang), key="voice_confirm_no", use_container_width=True):
                st.session_state["voice_pending_text"] = ""
                st.session_state["voice_last_answer_text"] = ""

    ans_txt = str(st.session_state.get("voice_last_answer_text", "") or "").strip()
    if ans_txt:
        st.caption(t("voice.transcript_title", lang))
        st.success(ans_txt)
        ans_tts = synthesize(ans_txt, lang=lang, speed=float(st.session_state.get("voice_last_answer_speed", 1.0)))
        if ans_tts.get("available") and ans_tts.get("audio_bytes"):
            st.audio(ans_tts["audio_bytes"], format="audio/wav", autoplay=False)
            st.caption(t("voice.autoplay_note", lang))
        else:
            st.caption(t(str(ans_tts.get("notice_key") or "voice.no_voice_notice"), lang))

    render_honest_statement(lang)
