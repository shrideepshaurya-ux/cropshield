"""Diagnostics Lab: crop-gate check, single-leaf classification, 48h IST spray timing, tank math & 1-page PDF."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.components.chat_panel import render_chat_panel
from app.components.ui_helpers import (
    ASSETS_DIR,
    PRESET_LABELS,
    get_localized_preset_label,
    get_pipeline,
    load_preset_bytes,
    render_action_banner,
    render_advisory_section,
    render_honest_statement,
    render_page_header,
    render_spray_windows_card,
)
from app.components.voice_panel import render_large_status_card
from src.hardware.relay_controller import read_dht22_serial_telemetry
from src.i18n.catalog import localize_action, localize_class, localize_crop, localize_reason_keys, t
from src.reporting.pdf_export import generate_diagnostic_pdf_bytes


def render_diagnostics() -> None:
    """Render full Diagnostics Lab page cleanly in selected language."""
    lang = render_page_header("diag.header_title", "diag.header_sub", key_suffix="diagnostics")
    pipe = get_pipeline()

    c_left, c_right = st.columns([1.05, 1.0], gap="large")

    # ==================================================================
    # INPUTS & OPTIONS
    # ==================================================================
    image_bytes: bytes | None = None
    filename: str = "upload.jpg"

    with c_left:
        with st.container(border=True):
            st.subheader(t("diag.panel_input", lang))
            mode_opts = ["preset", "upload", "webcam"]
            in_mode = st.radio(
                t("diag.input_mode", lang),
                options=mode_opts,
                format_func=lambda m: t(f"diag.mode_{m}", lang),
                horizontal=True,
                key="diag_input_mode_radio",
            )

            if in_mode == "preset":
                preset_keys = list(PRESET_LABELS.keys())
                chosen_preset = st.selectbox(
                    t("diag.choose_preset", lang),
                    options=preset_keys,
                    format_func=lambda fn: get_localized_preset_label(fn, lang),
                    key="diag_preset_select",
                )
                image_bytes = load_preset_bytes(ASSETS_DIR / "demo_presets", chosen_preset)
                filename = chosen_preset
            elif in_mode == "upload":
                up = st.file_uploader(
                    t("diag.upload_label", lang),
                    type=["jpg", "jpeg", "png", "webp"],
                    key="diag_file_uploader",
                )
                if up is not None:
                    image_bytes = up.getvalue()
                    filename = up.name
            else:
                cam = st.camera_input(t("diag.webcam_label", lang), key="diag_webcam_input")
                if cam is not None:
                    image_bytes = cam.getvalue()
                    filename = "webcam.jpg"

            t1, t2 = st.columns(2)
            with t1:
                field_mode = st.checkbox(t("diag.field_mode", lang), value=False, key="diag_field_mode_chk")
            with t2:
                use_adapter = st.checkbox(
                    t("diag.use_adapter", lang),
                    value=in_mode == "preset",
                    key=f"diag_adapter_{in_mode}",
                    help=t("diag.adapter_scope", lang),
                )
                st.caption(t("diag.simulation_notice", lang))

            location_label = st.text_input(t("diag.location_input", lang), value="", key="diag_location_txt")

    # ==================================================================
    # WEATHER TELEMETRY & SPRAYER TANK/AREA INPUTS
    # ==================================================================
    weather_data: dict | None = None
    lat_val: float | None = None
    lon_val: float | None = None
    demo_weather_default = in_mode == "preset"

    with c_right:
        with st.container(border=True):
            st.subheader(t("diag.panel_weather_calc", lang))
            wx_opts = ["manual", "openmeteo", "serial", "missing"]
            wx_mode = st.radio(
                t("diag.wx_mode", lang),
                options=wx_opts,
                format_func=lambda w: t(f"diag.wx_{w}", lang),
                horizontal=True,
                index=0 if demo_weather_default else 3,
                key=f"diag_wx_mode_{in_mode}",
            )

            if wx_mode == "manual":
                if demo_weather_default:
                    st.caption(t("diag.demo_weather_notice", lang))
                w1, w2, w3 = st.columns(3)
                with w1:
                    temp_c = st.number_input(t("diag.temp_c", lang), -5.0, 55.0, value=24.0 if demo_weather_default else None, step=0.5, key=f"diag_wx_temp_{in_mode}")
                    cur_rain = st.number_input(t("diag.cur_rain", lang), 0.0, 100.0, value=0.0 if demo_weather_default else None, step=0.1, key=f"diag_wx_rain_{in_mode}")
                with w2:
                    rh_pct = st.number_input(t("diag.rh_pct", lang), 5.0, 100.0, value=65.0 if demo_weather_default else None, step=1.0, key=f"diag_wx_rh_{in_mode}")
                    fc_prob = st.number_input(t("diag.fc_prob", lang), 0.0, 100.0, value=10.0 if demo_weather_default else None, step=5.0, key=f"diag_wx_fcprob_{in_mode}")
                with w3:
                    wind_kmh = st.number_input(t("diag.wind_kmh", lang), 0.0, 60.0, value=5.5 if demo_weather_default else None, step=0.5, key=f"diag_wx_wind_{in_mode}")
                    fc_rain = st.number_input(t("diag.fc_rain", lang), 0.0, 150.0, value=0.0 if demo_weather_default else None, step=0.5, key=f"diag_wx_fcrain_{in_mode}")
                weather_data = {
                    "source": "manual",
                    "temperature_c": temp_c,
                    "relative_humidity_pct": rh_pct,
                    "wind_speed_kmh": wind_kmh,
                    "current_rain_mm": cur_rain,
                    "forecast_max_rain_prob_pct": fc_prob,
                    "forecast_total_rain_mm": fc_rain,
                }
            elif wx_mode == "openmeteo":
                g1, g2 = st.columns(2)
                with g1:
                    lat_val = float(st.number_input(t("diag.lat", lang), -90.0, 90.0, 18.5204, format="%.4f", key="diag_wx_lat"))
                with g2:
                    lon_val = float(st.number_input(t("diag.lon", lang), -180.0, 180.0, 73.8567, format="%.4f", key="diag_wx_lon"))
            elif wx_mode == "serial":
                serial_port = st.text_input(t("diag.serial_port", lang), value="", key="diag_serial_port_txt").strip()
                pkt = read_dht22_serial_telemetry(serial_port) if serial_port else {}
                st.caption(t("diag.serial_partial_notice", lang))
                if pkt.get("ok"):
                    weather_data = {
                        "source": str(pkt.get("source", "serial_dht22")),
                        "temperature_c": pkt.get("temperature_c"),
                        "relative_humidity_pct": pkt.get("relative_humidity_pct"),
                    }
                elif serial_port:
                    st.warning(t("diag.dht_fail_banner", lang, err=pkt.get("error", "")))
            else:
                weather_data = None

            q1, q2, q3 = st.columns(3)
            with q1:
                tank_litres = float(
                    st.number_input(t("diag.tank_litres", lang), min_value=1.0, max_value=2000.0, value=15.0, step=1.0, key="diag_tank_l")
                )
            with q2:
                area_input = float(
                    st.number_input(t("diag.area_value", lang), min_value=0.0, max_value=500.0, value=1.0, step=0.5, key="diag_area_val")
                )
            with q3:
                area_unit = st.selectbox(
                    t("diag.area_unit", lang),
                    options=["acre", "hectare"],
                    format_func=lambda u: t("diag.unit_acre_opt", lang) if u == "acre" else t("diag.unit_ha_opt", lang),
                    key="diag_area_unit",
                )

    if not image_bytes:
        for key in ("last_result", "last_filename", "last_location"):
            st.session_state.pop(key, None)
        st.info(t("diag.upload_prompt", lang))
        render_honest_statement(lang)
        return

    with st.spinner(t("common.loading", lang)):
        result = pipe.run_bytes(
            image_bytes,
            filename=filename,
            weather_data=weather_data,
            latitude=lat_val,
            longitude=lon_val,
            field_mode=field_mode,
            use_field_adapter=use_adapter,
            use_crop_gate=True,
            relay_dry_run=True,
            tank_litres=tank_litres,
            area_value=area_input if area_input > 0 else None,
            area_unit=area_unit,
        )

    st.session_state["last_result"] = result
    st.session_state["last_filename"] = filename
    st.session_state["last_location"] = location_label

    # ==================================================================
    # TOP BANNERS & 1-PAGE PDF EXPORT
    # ==================================================================
    render_action_banner(result, lang=lang)
    render_large_status_card(result, lang=lang, key_prefix="diag_voice")

    if result.crop_result is not None:
        cr = result.crop_result
        cr_name = localize_crop(cr.name, lang)
        conf_pct = f"{cr.confidence * 100.0:.1f}"
        if cr.supported:
            st.success(f"{t('diag.crop_gate_title', lang)}: {t('diag.crop_gate_passed', lang, crop=cr_name, conf=conf_pct)}")
        else:
            params = {**cr.message_params, "crop": cr_name}
            st.error(f"{t('diag.crop_gate_title', lang)}: {t(cr.message_key, lang, **params)}")

    # Field adapter baseline vs adapted comparison
    fa_info = result.field_adapter_info or {}
    if fa_info.get("applied") and not fa_info.get("blocked_by_crop_gate"):
        b1, b2 = st.columns(2)
        with b1:
            base_cls = localize_class(fa_info.get("baseline_class"), lang)
            base_conf = float(fa_info.get("baseline_confidence", 0.0)) * 100.0
            st.info(f"**{t('diag.baseline_pred_label', lang)}:** {base_cls} ({base_conf:.1f}%)")
        with b2:
            if result.top_predictions and not result.decision.abstained:
                top_c = result.top_predictions[0]
                adapted_txt = f"{localize_class(top_c['class_name'], lang)} ({top_c['probability'] * 100.0:.1f}%)"
            else:
                adapted_txt = t("diag.no_preds_abstained", lang)
            st.info(f"**{t('diag.adapted_pred_label', lang)}:** {adapted_txt}")

    pdf_bytes = generate_diagnostic_pdf_bytes(
        result,
        filename=filename,
        sector_id=location_label or None,
        location_label=location_label or None,
        lang=lang,
    )
    st.download_button(
        label=t("diag.pdf_btn", lang, lang_code=lang.upper()),
        data=pdf_bytes,
        file_name=f"cropshield_report_{lang}.pdf",
        mime="application/pdf",
        key=f"diag_pdf_dl_{lang}",
        type="primary",
    )

    # ==================================================================
    # VISUAL TRIAD: INPUT LEAF | GRAD-CAM | ROUGH HSV OVERLAY
    # ==================================================================
    st.subheader(t("diag.triad_title", lang))
    v1, v2, v3 = st.columns(3)
    with v1:
        if result.quality.rgb_array is not None:
            st.image(result.quality.rgb_array, caption=t("diag.triad_input", lang), width="stretch")
        else:
            st.warning(t(result.quality.user_message_key, lang, **result.quality.user_message_params))
    with v2:
        if result.cam_overlay_rgb is not None:
            st.image(result.cam_overlay_rgb, caption=t("diag.triad_cam", lang), width="stretch")
        else:
            st.info(t("diag.no_cam", lang))
    with v3:
        if result.severity and result.severity.overlay_rgb is not None:
            st.image(result.severity.overlay_rgb, caption=t("diag.triad_hsv", lang), width="stretch")
            st.metric(t("diag.area_metric_label", lang), f"{result.severity.affected_area_pct:.2f}%")
            st.caption(t("sev.disclaimer", lang))

    # ==================================================================
    # ANALYTICAL CARDS: PREDICTION/CONFORMAL | WEATHER/WINDOWS | LOSS MATRIX
    # ==================================================================
    a1, a2, a3 = st.columns(3)

    with a1:
        with st.container(border=True):
            st.subheader(t("diag.card_pred", lang))
            if result.top_predictions and not result.decision.abstained:
                prob_rows = [
                    {
                        t("diag.prob_col_cls", lang): localize_class(p["class_name"], lang),
                        t("diag.prob_col_p", lang): round(float(p["probability"]) * 100.0, 1),
                    }
                    for p in result.top_predictions
                ]
                df_prob = pd.DataFrame(prob_rows)
                chart = (
                    alt.Chart(df_prob)
                    .mark_bar(cornerRadiusEnd=6, color="#059669")
                    .encode(
                        x=alt.X(f"{t('diag.prob_col_p', lang)}:Q", scale=alt.Scale(domain=[0, 100]), title=t("diag.prob_col_p", lang)),
                        y=alt.Y(f"{t('diag.prob_col_cls', lang)}:N", sort="-x", title=None),
                    )
                    .properties(height=150)
                )
                st.altair_chart(chart, use_container_width=True)
            else:
                st.warning(t("diag.no_preds_abstained", lang))

            conf_data = result.conformal or {}
            if conf_data.get("classes"):
                c_list = [localize_class(c["class_name"], lang) for c in conf_data["classes"]]
                st.caption(t("diag.conformal_label", lang, size=len(c_list)))
                st.write(c_list)

    with a2:
        with st.container(border=True):
            st.subheader(t("diag.card_wx", lang))
            if result.weather is not None:
                wx = result.weather
                st.markdown(f"**{t('pdf.status_badge', lang)}:** {t(f'wx.status_{wx.status}', lang)}")
                render_spray_windows_card(wx, lang=lang)
                wx_reasons = localize_reason_keys(wx.reason_keys, wx.reasons, lang)
                if wx_reasons:
                    st.caption(t("diag.wx_reasons_heading", lang))
                    for item in wx_reasons:
                        st.markdown(f"- {item}")

    with a3:
        with st.container(border=True):
            st.subheader(t("diag.card_loss", lang))
            losses = result.decision.expected_losses or {}
            if losses:
                df_loss = pd.DataFrame(
                    [
                        {
                            t("diag.expected_loss_col_act", lang): localize_action(act_k, lang),
                            t("diag.expected_loss_col_val", lang): val,
                        }
                        for act_k, val in losses.items()
                    ]
                )
                st.dataframe(df_loss, hide_index=True, use_container_width=True)
                st.caption(t(result.decision.costs_note_key, lang))
            if result.relay is not None:
                rel_txt = t(result.relay.reason_key, lang, **result.relay.reason_params)
                st.info(rel_txt)
                st.caption(t(result.relay.liquid_notice_key, lang))

    # ==================================================================
    # OFFICIAL ADVISORY & SAFETY SECTION
    # ==================================================================
    with st.container(border=True):
        render_advisory_section(result.advisory, lang=lang)

    with st.expander(t("chat.panel_title", lang), expanded=False):
        render_chat_panel(lang=lang, key_prefix="diag_panel", compact=True)

    render_honest_statement(lang)
