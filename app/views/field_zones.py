"""Zone Map: 12-sector polyhouse/nursery plot inspection across Tomato, Healthy Seedlings, and Non-Target Onion."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.components.ui_helpers import (
    ASSETS_DIR,
    get_pipeline,
    load_preset_bytes,
    render_honest_statement,
    render_kpi_card,
    render_page_header,
)
from src.decision.policy import ACTION_INTERVENE
from src.i18n.catalog import localize_action, localize_class, localize_crop, t

SECTORS = [f"{r}{c}" for r in ("A", "B", "C") for c in range(1, 5)]


def _sector_image_bytes(mode: str, idx: int) -> tuple[str, bytes]:
    preset_dir = ASSETS_DIR / "demo_presets"
    field_dir = ASSETS_DIR / "real_field_plot"
    ood_dir = ASSETS_DIR / "failure_gallery"

    if mode == "seedlings":
        files = sorted(field_dir.glob("*.*")) if field_dir.is_dir() else []
        if files:
            chosen = files[idx % len(files)]
            return chosen.name, chosen.read_bytes()
    elif mode == "onion":
        onion_files = [
            preset_dir / "07_real_onion_field_ood.jpg",
            ood_dir / "onion_13_false_tomato.jpg",
        ]
        avail = [p for p in onion_files if p.is_file()]
        if avail:
            chosen = avail[idx % len(avail)]
            return chosen.name, chosen.read_bytes()

    mixed = [
        "01_clear_diseased_tomato_early_blight.jpg",
        "02_healthy_grape.jpg",
        "05_real_indian_field_seedling.jpg",
        "07_real_onion_field_ood.jpg",
        "03_blurry_tomato_leaf.jpg",
        "04_unfamiliar_crop_apple_scab.jpg",
        "06_real_indian_field_seedling_2.jpg",
    ]
    fn = mixed[idx % len(mixed)]
    return fn, load_preset_bytes(preset_dir, fn)


def render_field_zones() -> None:
    """Render 12-sector field zone inspection dashboard in selected language."""
    lang = render_page_header("zone.header_title", "zone.header_sub", key_suffix="zones")
    pipe = get_pipeline()

    c1, c2 = st.columns([1.2, 1.0], gap="large")
    with c1:
        with st.container(border=True):
            plot_mode = st.radio(
                t("zone.plot_mode", lang),
                options=["mixed", "seedlings", "onion"],
                format_func=lambda m: t(f"zone.mode_{m}", lang),
                horizontal=False,
                key="zone_plot_mode_radio",
            )
            b1, b2 = st.columns(2)
            with b1:
                field_mode = st.checkbox(t("diag.field_mode", lang), value=False, key="zone_field_mode_chk")
            with b2:
                use_adapter = st.checkbox(t("diag.use_adapter", lang), value=True, key="zone_adapter_chk")

    with c2:
        with st.container(border=True):
            st.caption(t("zone.wx_controls", lang))
            s1, s2 = st.columns(2)
            with s1:
                temp_c = float(st.slider(t("diag.temp_c", lang), 10.0, 45.0, 24.0, step=0.5, key="zone_wx_temp"))
                wind_kmh = float(st.slider(t("diag.wind_kmh", lang), 0.0, 30.0, 5.5, step=0.5, key="zone_wx_wind"))
            with s2:
                rh_pct = float(st.slider(t("diag.rh_pct", lang), 20.0, 100.0, 65.0, step=1.0, key="zone_wx_rh"))
                fc_rain_prob = float(st.slider(t("diag.fc_prob", lang), 0.0, 100.0, 10.0, step=5.0, key="zone_wx_rainp"))

    wx = {
        "source": "manual",
        "temperature_c": temp_c,
        "relative_humidity_pct": rh_pct,
        "wind_speed_kmh": wind_kmh,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": fc_rain_prob,
        "forecast_total_rain_mm": 0.0 if fc_rain_prob < 50.0 else 3.5,
    }

    rows: list[dict[str, object]] = []
    thumbs: list[tuple[str, bytes]] = []
    with st.spinner(t("zone.running_analysis", lang)):
        for i, sid in enumerate(SECTORS):
            fn, raw = _sector_image_bytes(plot_mode, i)
            if not raw:
                continue
            res = pipe.run_bytes(
                raw,
                filename=fn,
                weather_data=wx,
                field_mode=field_mode,
                use_field_adapter=use_adapter,
                use_crop_gate=True,
            )
            crop_name = localize_crop(res.crop_result.name, lang) if res.crop_result else t("common.unknown", lang)
            if res.top_predictions and not res.decision.abstained:
                top_p = res.top_predictions[0]
                pred_disp = localize_class(top_p["class_name"], lang)
                conf_disp = f"{float(top_p['probability']) * 100.0:.1f}%"
                is_healthy = top_p["class_name"].lower().endswith("___healthy")
            else:
                pred_disp = t("adv.retake_or_expert", lang)
                c_val = res.crop_result.confidence if (res.crop_result and not res.crop_result.supported) else 0.0
                conf_disp = f"{float(c_val) * 100.0:.1f}%"
                is_healthy = False

            area_str = f"{res.severity.affected_area_pct:.2f}%" if res.severity else t("common.na", lang)
            act_disp = localize_action(res.decision.action, lang, action_key=getattr(res.decision, "action_key", None))
            pump_str = t("common.yes", lang) if res.relay and res.relay.pump_on else t("common.no", lang)

            rows.append(
                {
                    "sid": sid,
                    "crop": crop_name,
                    "pred": pred_disp,
                    "conf": conf_disp,
                    "area": area_str,
                    "action": act_disp,
                    "raw_action": res.decision.action,
                    "pump": pump_str,
                    "healthy": is_healthy,
                    "abstained": bool(res.decision.abstained),
                }
            )
            if i < 6:
                thumbs.append((sid, raw))

    k1, k2, k3, k4 = st.columns(4)
    n_scanned = len(rows)
    n_healthy = sum(1 for r in rows if r["healthy"])
    n_interv = sum(1 for r in rows if r["raw_action"] == ACTION_INTERVENE)
    n_blocked = sum(1 for r in rows if r["abstained"])

    with k1:
        render_kpi_card(t("zone.kpi_scanned", lang), str(n_scanned), t(f"zone.mode_{plot_mode}", lang))
    with k2:
        render_kpi_card(t("zone.kpi_healthy", lang), str(n_healthy), t("status.healthy", lang))
    with k3:
        render_kpi_card(t("zone.kpi_intervene", lang), str(n_interv), localize_action(ACTION_INTERVENE, lang))
    with k4:
        render_kpi_card(t("zone.kpi_blocked", lang), str(n_blocked), t("status.unsure_expert", lang))

    col_act = t("zone.col_action", lang)
    col_cnt = t("zone.kpi_scanned", lang)
    df_display = pd.DataFrame(
        [
            {
                t("zone.col_sector", lang): r["sid"],
                t("zone.col_crop", lang): r["crop"],
                t("zone.col_pred", lang): r["pred"],
                t("zone.col_conf", lang): r["conf"],
                t("zone.col_area", lang): r["area"],
                col_act: r["action"],
                t("zone.col_pump", lang): r["pump"],
            }
            for r in rows
        ]
    )

    c_tbl, c_ch = st.columns([1.45, 1.0], gap="large")
    with c_tbl:
        st.dataframe(df_display, hide_index=True, use_container_width=True)
    with c_ch:
        counts = df_display[col_act].value_counts().reset_index()
        counts.columns = [col_act, col_cnt]
        chart = (
            alt.Chart(counts)
            .mark_bar(cornerRadiusEnd=6, color="#0B2B22")
            .encode(
                x=alt.X(f"{col_cnt}:Q", title=col_cnt),
                y=alt.Y(f"{col_act}:N", sort="-x", title=None),
            )
            .properties(height=240, title=t("zone.chart_title", lang))
        )
        st.altair_chart(chart, use_container_width=True)

    st.subheader(t("zone.strip_title", lang))
    t_cols = st.columns(max(1, len(thumbs)))
    for col, (sid, img_b) in zip(t_cols, thumbs):
        with col:
            st.image(img_b, caption=t("zone.sector_label", lang, sid=sid), width="stretch")

    render_honest_statement(lang)
