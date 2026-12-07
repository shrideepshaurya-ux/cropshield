"""Page 3: CropShield Official Advisory, Dose Calculator & Hardware Safety Interlock."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from app.components.ui_helpers import (
    render_advisory_section,
    render_honest_statement,
    run_default_demo_if_empty,
)
from src.advisory.lookup import compute_label_dose_mix, lookup_advisory


def render_advisory_safety(repo_root: Path) -> None:
    """Render official extension guidance, mandatory 5 safety pillars, dose arithmetic, and relay."""
    st.html(
        '<h1 style="margin:0; color:#0B2B22; font-size:1.85rem;">Advisory, Dose Helper & Safety Interlock</h1>'
        '<p style="margin:0.2rem 0 1rem 0; color:#475569; font-size:0.94rem;">'
        'Official CIB&amp;RC / ICAR / TNAU extension lookup (never model-generated), farmer-entered arithmetic calculator, and water-only relay status.'
        '</p>'
    )

    result = run_default_demo_if_empty(repo_root)
    advisory_csv = repo_root / "configs" / "advisory.csv"
    weather_yaml = repo_root / "configs" / "weather_rules.yaml"

    mode = st.radio(
        "Advisory inspection mode",
        ["Synced with Diagnostics Lab", "Inspect Any Class in Advisory Table"],
        horizontal=True,
    )

    if mode == "Synced with Diagnostics Lab" and result is not None:
        active_file = st.session_state.get("last_filename", "preset.jpg")
        st.caption(
            f"Showing guidance synced to active image `{active_file}` "
            f"(Recommended Action: **{result.decision.action if result.decision else 'N/A'}**)."
        )
        render_advisory_section(result.advisory)
    else:
        split_meta_cls = sorted(
            pd.read_csv(advisory_csv)["disease"].tolist()
            + ["Tomato___Target_Spot", "Tomato___Septoria_leaf_spot", "Grape___Esca_(Black_Measles)"]
        )
        unique_classes = sorted(set(split_meta_cls))
        picked = st.selectbox("Select crop-disease class to inspect", unique_classes)
        render_advisory_section(lookup_advisory(picked, abstained=False, csv_path=advisory_csv))

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    st.subheader("Five Mandatory Chemical Safety & Regulatory Pillars")
    pillars = [
        ("1. Product Label", "Follow registered CIB&RC label instructions and state regulations."),
        ("2. Personal PPE", "Wear gloves, goggles, mask, and protective clothing while mixing & spraying."),
        ("3. Pre-Harvest (PHI)", "Strictly wait the full Pre-Harvest Interval before harvesting produce."),
        ("4. Bees & Water", "Avoid spraying during active pollinator foraging and maintain water buffers."),
        ("5. Resistance", "Rotate FRAC/IRAC mode-of-action groups across consecutive sprays."),
    ]
    p_cols = st.columns(5, gap="small")
    for col, (p_title, p_desc) in zip(p_cols, pillars):
        with col:
            st.html(
                '<div class="cs-stage-card">'
                f'<div class="cs-stage-title">{html.escape(p_title)}</div>'
                f'<div class="cs-stage-desc">{html.escape(p_desc)}</div>'
                "</div>"
            )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    col_dose, col_relay = st.columns(2, gap="large")

    with col_dose:
        with st.container(border=True):
            st.subheader("Label-Rate Dose Arithmetic Helper")
            st.caption(
                "Performs pure arithmetic ONLY on the numeric rate you read directly from your "
                "physical product label. CropShield never generates or recommends doses."
            )
            d1, d2 = st.columns(2)
            with d1:
                rate_per_l = st.number_input("Label rate per Liter", 0.0, 500.0, 2.5, 0.25)
                tank_l = st.number_input("Tank volume (Liters)", 0.0, 2000.0, 15.0, 1.0)
            with d2:
                rate_per_ha = st.number_input("Optional rate per Hectare", 0.0, 10000.0, 0.0, 50.0)
                area_ha = st.number_input("Treated area (Hectares)", 0.0, 500.0, 0.0, 0.1)
            unit_lbl = st.text_input("Unit (e.g. g or mL)", value="g or mL")

            if (rate_per_l > 0 and tank_l > 0) or (rate_per_ha > 0 and area_ha > 0):
                calc = compute_label_dose_mix(
                    label_rate_per_liter=rate_per_l if (rate_per_l > 0 and tank_l > 0) else None,
                    tank_volume_liters=tank_l if (rate_per_l > 0 and tank_l > 0) else None,
                    label_rate_per_hectare=rate_per_ha if (rate_per_ha > 0 and area_ha > 0) else None,
                    treated_area_hectares=area_ha if (rate_per_ha > 0 and area_ha > 0) else None,
                    unit_label=unit_lbl,
                )
                if "tank_total_product" in calc:
                    st.success(f"Tank mix total: **{calc['tank_total_product']} {unit_lbl}** for **{tank_l:.1f} L**")
                if "area_total_product" in calc:
                    st.info(f"Field area total: **{calc['area_total_product']} {unit_lbl}** for **{area_ha:.2f} ha**")

    with col_relay:
        with st.container(border=True):
            st.subheader("Water-Only Hardware Relay Interlock")
            st.caption(
                "Actuation is hardware-gated and enabled strictly when the active diagnosis passes "
                "all quality/reliability/weather checks and recommends 'Consider intervention'."
            )
            if result is not None and result.relay is not None:
                r = result.relay
                pill_cls = "cs-pill-red" if r.pump_on else "cs-pill-green"
                state_lbl = "RELAY ON (WATER PULSE PERMITTED)" if r.pump_on else "RELAY SAFE OFF"
                serial_cmd = "PULSE:1.50\\n" if r.pump_on else "OFF\\n"
                st.html(
                    f'<div style="margin:0.4rem 0 0.8rem 0;"><span class="cs-pill {pill_cls}">{state_lbl}</span></div>'
                    f'<p style="font-size:0.9rem; color:#334155;"><strong>Mode:</strong> <span class="cs-mono">{html.escape(r.mode)}</span></p>'
                    f'<p style="font-size:0.9rem; color:#334155;"><strong>Interlock Reason:</strong> {html.escape(r.reason)}</p>'
                    f'<p style="font-size:0.86rem; color:#475569;"><strong>Serial Command Preview (9600 baud):</strong> <code>{serial_cmd}</code></p>'
                )
                st.caption(r.liquid_notice)
            else:
                st.info("Run Diagnostics Lab to inspect live relay interlock state.")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    tab_adv, tab_wx = st.tabs(["Curated Advisory CSV Table", "Cited Weather Rules"])
    with tab_adv:
        if advisory_csv.is_file():
            st.dataframe(pd.read_csv(advisory_csv), use_container_width=True)
    with tab_wx:
        if weather_yaml.is_file():
            wx_cfg = yaml.safe_load(weather_yaml.read_text(encoding="utf-8"))
            st.json(wx_cfg)

    render_honest_statement()
