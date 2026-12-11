"""UI language selector, query_params/session persistence, and backwards-compatible tr() wrapper."""

from __future__ import annotations

import streamlit as st

from src.i18n.catalog import DEFAULT_LANG, SUPPORTED_LANGS, load_catalog, normalize_lang, t

LANG_OPTIONS: dict[str, str] = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
}

# Backwards compatibility for tests inspecting app.components.i18n.TRANSLATIONS / tr()
TRANSLATIONS: dict[str, dict[str, object]] = {}
for _code in ("EN", "HI"):
    _cat = load_catalog(_code)
    TRANSLATIONS[_code] = {
        "diag_title": t("diag.header_title", _code),
        "actions": [
            t("act.no_spray_monitor", _code),
            t("act.consider_intervention", _code),
            t("act.delay_reassess", _code),
            t("act.expert_verification", _code),
        ],
        **_cat,
    }


def get_active_lang() -> str:
    """Read persisted UI language from session_state -> query_params -> default 'en'."""
    if "ui_lang" in st.session_state:
        code = normalize_lang(st.session_state["ui_lang"])
    else:
        try:
            qp = st.query_params.get("lang")
        except Exception:
            qp = None
        code = normalize_lang(qp) if qp else DEFAULT_LANG
        st.session_state["ui_lang"] = code

    try:
        if st.query_params.get("lang") != code:
            st.query_params["lang"] = code
    except Exception:
        pass
    return code


def _on_lang_change(widget_key: str) -> None:
    chosen = normalize_lang(st.session_state.get(widget_key))
    st.session_state["ui_lang"] = chosen
    try:
        st.query_params["lang"] = chosen
    except Exception:
        pass


def render_language_selector(key_suffix: str = "global") -> str:
    """Render stable-key language selector on top bar and persist selection."""
    active = get_active_lang()
    widget_key = f"cropshield_lang_select_{key_suffix}"
    if st.session_state.get(widget_key) != active:
        st.session_state[widget_key] = active

    chosen = st.selectbox(
        t("lang.label", active),
        options=list(SUPPORTED_LANGS),
        format_func=lambda code: t(f"lang.{code}", active),
        key=widget_key,
        on_change=_on_lang_change,
        args=(widget_key,),
    )
    code = normalize_lang(chosen)
    st.session_state["ui_lang"] = code
    try:
        if st.query_params.get("lang") != code:
            st.query_params["lang"] = code
    except Exception:
        pass
    return code


def tr(key: str, lang: str | None = None, **kwargs: object) -> object:
    """Translate either legacy test keys ('diag_title', 'actions') or canonical flat keys."""
    code = normalize_lang(lang or get_active_lang())
    upper = code.upper()
    if key == "actions":
        return TRANSLATIONS[upper]["actions"]
    if key == "diag_title":
        return TRANSLATIONS[upper]["diag_title"]
    return t(key, code, **kwargs)
