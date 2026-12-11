"""Overview landing page for CropShield precision crop decision platform."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.components.ui_helpers import (
    ASSETS_DIR,
    META_DIR,
    load_json_safe,
    render_honest_statement,
    render_kpi_card,
    render_page_header,
)
from src.i18n.catalog import t


def _pct_str(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100.0:.{digits}f}%"


def render_overview() -> None:
    """Render high-contrast localized Overview landing view."""
    lang = render_page_header("app.brand_name", "app.tagline", key_suffix="overview")

    hero_html = (
        '<div class="cs-hero">'
        f'<div class="cs-hero-badge">{html.escape(t("ui.hero_eyebrow", lang))}</div>'
        f'<h1 class="cs-hero-title">{html.escape(t("ui.hero_title", lang))}</h1>'
        f'<p class="cs-hero-sub">{html.escape(t("ui.hero_sub", lang))}</p>'
        "</div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # Load verified metrics directly from saved JSON artifacts (zero hardcoded invented metrics)
    honesty = load_json_safe(META_DIR / "statistics_honesty_audit.json")
    headline = honesty.get("headline_metrics_95ci", {})
    pv_ci = headline.get("pv_onnx_test_accuracy", [None, None, None])

    audit_after = load_json_safe(META_DIR / "field_adapter_audit_after.json")
    cfg_d = audit_after.get("Config_D_full_debiased_Adapter_Plus_CropGate", {})
    seedlings = cfg_d.get("grouped_field_seedlings_test", {})
    onion = cfg_d.get("onion_15_ood", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        pv_val = _pct_str(pv_ci[0], 2) if isinstance(pv_ci, list) and pv_ci[0] is not None else "-"
        render_kpi_card(t("ui.kpi_pv_acc", lang), pv_val, t("ui.kpi_pv_sub", lang))
    with k2:
        hlth_ci = seedlings.get("healthy_or_false_tomato_rate", [None])
        hlth_val = _pct_str(hlth_ci[0], 1) if isinstance(hlth_ci, list) and hlth_ci[0] is not None else "-"
        render_kpi_card(t("ui.kpi_seedling", lang), hlth_val, t("ui.kpi_seedling_sub", lang))
    with k3:
        on_ci = onion.get("abstain_or_reject_rate", [None])
        on_val = _pct_str(on_ci[0], 1) if isinstance(on_ci, list) and on_ci[0] is not None else "-"
        render_kpi_card(t("ui.kpi_onion", lang), on_val, t("ui.kpi_onion_sub", lang))
    with k4:
        field_bench = load_json_safe(META_DIR / "field_robustness_benchmark.json")
        raw_lat = (
            field_bench.get("modes", {})
            .get("baseline_clean_onnx", {})
            .get("median_latency_ms")
        )
        lat_val = f"{float(raw_lat):.1f} ms" if raw_lat is not None else "CPU ONNX"
        render_kpi_card(t("ui.kpi_latency", lang), lat_val, t("ui.kpi_latency_sub", lang))

    st.subheader(t("ui.showcase_title", lang))
    sc1, sc2 = st.columns(2)
    tomato_img = ASSETS_DIR / "demo_presets" / "05_real_indian_field_seedling.jpg"
    onion_img = ASSETS_DIR / "demo_presets" / "07_real_onion_field_ood.jpg"
    with sc1:
        if tomato_img.is_file():
            st.image(str(tomato_img), caption=t("ui.showcase_tomato_cap", lang), width="stretch")
    with sc2:
        if onion_img.is_file():
            st.image(str(onion_img), caption=t("ui.showcase_onion_cap", lang), width="stretch")

    st.subheader(t("ui.overview_stages_title", lang))
    cols = st.columns(5)
    for idx, col in enumerate(cols, start=1):
        with col:
            card_html = (
                '<div class="cs-stage-card">'
                f'<div class="cs-stage-num">0{idx}</div>'
                f'<div class="cs-stage-title">{html.escape(t(f"ui.stage{idx}_title", lang))}</div>'
                f'<div class="cs-stage-desc">{html.escape(t(f"ui.stage{idx}_desc", lang))}</div>'
                "</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)

    p1, p2 = st.columns(2)
    with p1:
        info_left = (
            '<div class="cs-card-3d">'
            f'<div class="cs-stage-title">{html.escape(t("ui.design_principle_title", lang))}</div>'
            f'<div class="cs-stage-desc">{html.escape(t("ui.design_principle_body", lang))}</div>'
            "</div>"
        )
        st.markdown(info_left, unsafe_allow_html=True)
    with p2:
        info_right = (
            '<div class="cs-card-3d">'
            f'<div class="cs-stage-title">{html.escape(t("ui.single_site_title", lang))}</div>'
            f'<div class="cs-stage-desc">{html.escape(t("ui.single_site_body", lang))}</div>'
            "</div>"
        )
        st.markdown(info_right, unsafe_allow_html=True)

    render_honest_statement(lang)
