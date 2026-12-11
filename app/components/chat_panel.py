"""Reusable Ask CropShield Grounded Chatbot UI component (read-only, strictly localized)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.chat.engine import CropShieldChatEngine
from src.chat.guardrails import MAX_QUERY_CHARS
from src.config.features import get_feature_flags
from src.i18n.catalog import localize_action, localize_class, localize_crop, t

REPO_ROOT = Path(__file__).resolve().parents[2]


@st.cache_resource(show_spinner=False)
def get_chat_engine() -> CropShieldChatEngine:
    return CropShieldChatEngine(repo_root=REPO_ROOT, lazy_embedder=True)


def _record_feedback(question_text: str, answer_id: str, rating: str) -> None:
    """Store ONLY question_text + answer_id + rating in session state (zero personal data)."""
    fb_list = st.session_state.setdefault("chat_feedback", [])
    fb_list.append(
        {
            "question_text": question_text,
            "answer_id": answer_id,
            "rating": rating,
        }
    )


def render_chat_panel(lang: str, key_prefix: str = "main", compact: bool = False) -> None:
    """Render grounded Ask CropShield assistant with chips, sources, confidence, and thumbs feedback."""
    engine = get_chat_engine()
    flags = get_feature_flags(REPO_ROOT / "configs" / "features.yaml")
    last_res = st.session_state.get("last_result")

    # Show structured scan context banner (read-only)
    if last_res is not None and getattr(last_res, "decision", None) is not None:
        cr = getattr(last_res, "crop_result", None)
        preds = list(getattr(last_res, "top_predictions", []) or [])
        abstained = bool(last_res.decision.abstained)
        crop_disp = localize_crop(cr.name if cr else "unknown", lang)
        dis_disp = localize_class(preds[0]["class_name"], lang) if (preds and not abstained) else t("adv.retake_or_expert", lang)
        act_disp = localize_action(last_res.decision.action, lang, action_key=getattr(last_res.decision, "action_key", None))
        wx_st = getattr(getattr(last_res, "weather", None), "status", "unknown")
        wx_disp = t(f"wx.status_{wx_st}", lang)
        st.info(
            t(
                "chat.context_active",
                lang,
                crop=crop_disp,
                disease=dis_disp,
                action=act_disp,
                weather=wx_disp,
            )
        )
    else:
        st.info(t("chat.context_none", lang))

    llm_state = t("common.yes", lang) if flags.CHAT_LLM_ENABLED else t("common.no", lang)
    st.caption(t("chat.llm_toggle_note", lang, status=llm_state))

    # Suggested-question chips (shortcuts only; user can type anything)
    st.caption(t("chat.chips_title", lang))
    chip_keys = ["chat.chip_1", "chat.chip_2", "chat.chip_3", "chat.chip_4", "chat.chip_5"]
    chip_cols = st.columns(len(chip_keys) if not compact else 2)
    chosen_chip: str | None = None
    for idx, ck in enumerate(chip_keys):
        col = chip_cols[idx % len(chip_cols)]
        chip_txt = t(ck, lang)
        with col:
            if st.button(chip_txt, key=f"{key_prefix}_chip_{idx}"):
                chosen_chip = chip_txt

    in_col, btn_col, clr_col = st.columns([4.0, 0.9, 1.0])
    with in_col:
        typed = st.text_input(
            t("chat.input_label", lang),
            placeholder=t("chat.input_placeholder", lang),
            max_chars=MAX_QUERY_CHARS,
            key=f"{key_prefix}_chat_input",
        )
    with btn_col:
        ask_clicked = st.button(t("chat.send_btn", lang), key=f"{key_prefix}_chat_send", type="primary")
    with clr_col:
        if st.button(t("chat.clear_btn", lang), key=f"{key_prefix}_chat_clear"):
            st.session_state["chat_history"] = []
            st.session_state["chat_query_count"] = 0

    query_to_run = chosen_chip if chosen_chip else (typed.strip() if ask_clicked and typed.strip() else None)
    if query_to_run:
        q_count = int(st.session_state.get("chat_query_count", 0))
        res_dict = engine.answer(
            query_to_run,
            lang=lang,
            scan_result=last_res,
            session_query_count=q_count,
        )
        st.session_state["chat_query_count"] = q_count + 1
        hist: list[dict[str, Any]] = st.session_state.setdefault("chat_history", [])
        hist.append(res_dict)

    history: list[dict[str, Any]] = list(st.session_state.get("chat_history", []))
    for idx, item in enumerate(reversed(history[-6:])):
        ans_id = str(item.get("answer_id", f"idx_{idx}"))
        with st.container(border=True):
            st.markdown(f"**{t('chat.q_prefix', lang)}:** {item.get('query', '')}")
            st.markdown(str(item.get("answer", "")))

            conf_lbl = str(item.get("confidence_label", "limited"))
            conf_txt = t(f"chat.conf_{conf_lbl}", lang)
            mode_key = f"chat.mode_{item.get('mode', 'extractive')}"
            mode_txt = t(mode_key, lang)
            st.caption(f"{conf_txt} | {t('chat.mode_label', lang)}: {mode_txt}")

            sources = list(item.get("sources", []) or [])
            if sources:
                st.caption(t("chat.sources_heading", lang))
                for src in sources:
                    st.markdown(
                        f"- {src.get('source_title', '')} ({src.get('source_url', '')}) — "
                        f"{t('common.last_verified', lang)}: {src.get('last_verified_date', '')}"
                    )

            fb_cols = st.columns([2.2, 1.0, 1.0])
            with fb_cols[0]:
                st.caption(t("chat.feedback_prompt", lang))
            with fb_cols[1]:
                if st.button(t("chat.feedback_up", lang), key=f"{key_prefix}_fb_up_{ans_id}_{idx}"):
                    _record_feedback(str(item.get("query", "")), ans_id, "up")
                    st.success(t("chat.feedback_saved", lang, rating=t("chat.feedback_up", lang)))
            with fb_cols[2]:
                if st.button(t("chat.feedback_down", lang), key=f"{key_prefix}_fb_dn_{ans_id}_{idx}"):
                    _record_feedback(str(item.get("query", "")), ans_id, "down")
                    st.info(t("chat.feedback_saved", lang, rating=t("chat.feedback_down", lang)))
