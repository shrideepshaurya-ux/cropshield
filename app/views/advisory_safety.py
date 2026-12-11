"""Advisory & Safety Page: verified labels, custom tank arithmetic calculator, relay interlock & rules."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from app.components.chat_panel import render_chat_panel
from app.components.ui_helpers import (
    REPO_ROOT,
    render_advisory_section,
    render_honest_statement,
    render_page_header,
    run_default_demo_if_empty,
)
from app.components.voice_panel import render_report_listen_button
from src.advisory.lookup import (
    MANDATORY_SAFETY_REMINDER_KEYS,
    compute_label_dose_mix,
    load_advisory_table,
    lookup_advisory,
)
from src.i18n.catalog import localize_class, localize_crop, t
from src.reporting.pdf_export import generate_diagnostic_pdf_bytes


def render_advisory_safety() -> None:
    """Render Official Advisory & Safety view cleanly in selected language."""
    lang = render_page_header("adv_page.header_title", "adv_page.header_sub", key_suffix="advisory")
    run_default_demo_if_empty()

    csv_path = REPO_ROOT / "configs" / "advisory.csv"
    wx_yaml_path = REPO_ROOT / "configs" / "weather_rules.yaml"
    table = load_advisory_table(csv_path)

    c_top1, c_top2 = st.columns([1.2, 1.0], gap="large")
    with c_top1:
        view_mode = st.radio(
            t("adv_page.view_mode", lang),
            options=["live", "browse"],
            format_func=lambda m: t(f"adv_page.mode_{m}", lang),
            horizontal=True,
            key="adv_page_view_mode",
        )

    last_res = st.session_state.get("last_result")
    with c_top2:
        if last_res is not None:
            loc_lbl = st.session_state.get("last_location", "")
            pdf_bytes = generate_diagnostic_pdf_bytes(
                last_res,
                filename=st.session_state.get("last_filename", "scan.jpg"),
                sector_id=loc_lbl or None,
                location_label=loc_lbl or None,
                lang=lang,
            )
            st.download_button(
                label=t("diag.pdf_btn", lang, lang_code=lang.upper()),
                data=pdf_bytes,
                file_name=f"cropshield_report_{lang}.pdf",
                mime="application/pdf",
                key=f"adv_pdf_dl_{lang}",
                type="primary",
            )
            render_report_listen_button(last_res, lang=lang, key_prefix="adv_voice")

    if view_mode == "live" and last_res is not None:
        with st.container(border=True):
            render_advisory_section(last_res.advisory, lang=lang)
    else:
        cls_list = list(table.keys())
        chosen_cls = st.selectbox(
            t("adv_page.select_class", lang),
            options=cls_list,
            format_func=lambda c: localize_class(c, lang),
            key="adv_page_class_select",
        )
        c_t1, c_t2, c_t3 = st.columns(3)
        with c_t1:
            b_tank = float(
                st.number_input(t("diag.tank_litres", lang), 1.0, 2000.0, 15.0, step=1.0, key="adv_browse_tank_l")
            )
        with c_t2:
            b_area = float(
                st.number_input(t("diag.area_value", lang), 0.0, 500.0, 1.0, step=0.5, key="adv_browse_area_v")
            )
        with c_t3:
            b_unit = st.selectbox(
                t("diag.area_unit", lang),
                options=["acre", "hectare"],
                format_func=lambda u: t("diag.unit_acre_opt", lang) if u == "acre" else t("diag.unit_ha_opt", lang),
                key="adv_browse_area_u",
            )
        # Note: Browse mode previews static reference table entries (not a live field prescription)
        st.info(t("adv_page.browse_preview_note", lang))
        preview_adv = lookup_advisory(
            chosen_cls,
            abstained=False,
            csv_path=csv_path,
            quality_passed=True,
            crop_supported=True,
            action="Consider intervention",
            tank_litres=b_tank,
            area_value=b_area if b_area > 0 else None,
            area_unit=b_unit,
        )
        with st.container(border=True):
            render_advisory_section(preview_adv, lang=lang)

    # ==================================================================
    # PILLARS | CUSTOM TANK CALCULATOR | HARDWARE INTERLOCK CARD
    # ==================================================================
    col_p, col_calc = st.columns([1.05, 1.0], gap="large")
    with col_p:
        with st.container(border=True):
            st.subheader(t("adv_page.pillars_title", lang))
            for pk in MANDATORY_SAFETY_REMINDER_KEYS:
                st.markdown(f"- {t(pk, lang)}")

        relay_html = (
            '<div class="cs-card-3d">'
            f'<div class="cs-stage-title">{html.escape(t("adv_page.relay_card_title", lang))}</div>'
            f'<div class="cs-stage-desc">{html.escape(t("adv_page.relay_card_body", lang))}</div>'
            "</div>"
        )
        st.markdown(relay_html, unsafe_allow_html=True)

    with col_calc:
        with st.container(border=True):
            st.subheader(t("adv_page.calc_title", lang))
            st.caption(t("adv_page.calc_note", lang))
            rate = float(st.number_input(t("adv_page.rate_per_l", lang), 0.1, 200.0, 2.0, step=0.1, key="adv_calc_rate"))
            tank = float(st.number_input(t("adv_page.custom_tank_l", lang), 1.0, 2000.0, 15.0, step=1.0, key="adv_calc_tank"))
            unit_choice = st.selectbox(
                t("adv_page.calc_title", lang),
                options=["g", "ml"],
                format_func=lambda u: t(f"pdf.unit_{u}", lang),
                key="adv_calc_unit",
                label_visibility="collapsed",
            )
            mix = compute_label_dose_mix(
                label_rate_per_liter=rate,
                tank_volume_liters=tank,
                unit_label=t(f"pdf.unit_{unit_choice}", lang),
            )
            st.success(
                t(
                    "adv_page.calc_tank_result",
                    lang,
                    tank=tank,
                    total=mix["tank_total_product"],
                    unit=mix["unit_label"],
                )
            )
            st.caption(t("legal.disclaimer", lang))

    # ==================================================================
    # REFERENCE TABS: FULL CSV TABLE & CITED WEATHER RULES
    # ==================================================================
    tab_csv, tab_wx = st.tabs([t("adv_page.tab_csv", lang), t("adv_page.tab_wx", lang)])
    with tab_csv:
        csv_rows = []
        for cls_id, row in table.items():
            dmin, dmax, du = row.get("dose_min_per_litre", ""), row.get("dose_max_per_litre", ""), row.get("dose_unit", "")
            u_disp = t(f"pdf.unit_{du.lower()}", lang) if du.lower() in ("g", "ml", "l") else du
            dose_disp = (
                f"{dmin}-{dmax} {u_disp}" if (dmin and dmax and dmin != dmax) else (f"{dmin} {u_disp}" if dmin else t("common.na", lang))
            )
            raw_st = str(row.get("status", "UNVERIFIED")).strip()
            mapped_st = "UNVERIFIED_CONSULT_AGRONOMIST" if raw_st == "UNVERIFIED" else raw_st
            st_key = f"adv.status_{mapped_st}"
            st_disp = t(st_key, lang) if t(st_key, lang) != st_key else row.get("status", "")
            phi_key = f"adv_row.{cls_id}.phi"
            phi_val = t(phi_key, lang)
            phi_disp = phi_val if phi_val != phi_key else row.get("phi_days", "")
            csv_rows.append(
                {
                    t("adv_page.csv_crop", lang): localize_crop(row.get("crop", ""), lang),
                    t("adv_page.csv_disease", lang): localize_class(cls_id, lang),
                    t("adv_page.csv_type", lang): t(f"adv.type_{row.get('disease_type', 'unknown')}", lang),
                    t("adv_page.csv_ai", lang): row.get("active_ingredient", ""),
                    t("adv_page.csv_group", lang): row.get("frac_irac_group", ""),
                    t("adv_page.csv_dose", lang): dose_disp,
                    t("adv_page.csv_phi", lang): phi_disp,
                    t("adv_page.csv_status", lang): st_disp,
                }
            )
        st.dataframe(pd.DataFrame(csv_rows), hide_index=True, use_container_width=True)

    with tab_wx:
        wx_cfg = yaml.safe_load(Path(wx_yaml_path).read_text(encoding="utf-8"))
        wx_rules = wx_cfg.get("rules", {})
        sources_by_id = {s["id"]: s for s in wx_cfg.get("sources", [])}
        wx_rows = []
        for rname, rcfg in wx_rules.items():
            sid = rcfg.get("source_id", "")
            src_url = sources_by_id.get(sid, {}).get("url", "")
            wx_rows.append(
                {
                    t("adv_page.wx_rule", lang): str(rname),
                    t("adv_page.wx_threshold", lang): str(rcfg),
                    t("adv_page.wx_source", lang): src_url,
                }
            )
        st.dataframe(pd.DataFrame(wx_rows), hide_index=True, use_container_width=True)

    with st.expander(t("chat.panel_title", lang), expanded=False):
        render_chat_panel(lang=lang, key_prefix="adv_panel", compact=True)

    render_honest_statement(lang)
