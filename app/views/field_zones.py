"""Page 5: CropShield Multi-Sector Field Zone Spray Map & Blanket Savings Estimator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from app.components.i18n import render_language_selector, tr
from app.components.ui_helpers import get_pipeline, load_preset_bytes, render_honest_statement, render_kpi_card

SECTORS_3X4 = [f"{r}{c}" for r in ("A", "B", "C") for c in (1, 2, 3, 4)]

DEFAULT_PLOT_SCENARIOS = [
    ("A1", "02_healthy_grape.jpg"),
    ("A2", "02_healthy_grape.jpg"),
    ("A3", "01_clear_diseased_tomato_early_blight.jpg"),
    ("A4", "02_healthy_grape.jpg"),
    ("B1", "02_healthy_grape.jpg"),
    ("B2", "01_clear_diseased_tomato_early_blight.jpg"),
    ("B3", "04_unfamiliar_crop_apple_scab.jpg"),
    ("B4", "02_healthy_grape.jpg"),
    ("C1", "02_healthy_grape.jpg"),
    ("C2", "03_blurry_tomato_leaf.jpg"),
    ("C3", "01_clear_diseased_tomato_early_blight.jpg"),
    ("C4", "02_healthy_grape.jpg"),
]


def render_field_zones(repo_root: Path) -> None:
    """Render 12-sector spatial plot prescription map and targeted spray volume savings."""
    lang = render_language_selector()
    st.html(
        f'<h1 style="margin:0; color:#0B2B22; font-size:1.85rem;">{tr("zones_title", lang)}</h1>'
        f'<p style="margin:0.2rem 0 1rem 0; color:#475569; font-size:0.94rem;">{tr("zones_sub", lang)}</p>'
    )

    pipeline = get_pipeline(str(repo_root))
    preset_dir = repo_root / "app" / "assets" / "demo_presets"

    with st.container(border=True):
        c_mode, c_wx1, c_wx2, c_wx3 = st.columns([1.6, 1.0, 1.0, 1.0])
        with c_mode:
            scan_mode = st.radio(
                "Plot Input Mode",
                [
                    "Single-Site Field Nursery Plot (12 Plot-Grouped Unseen Seedlings)",
                    "Simulated 12-Sector Plot (Lab + Mixed Presets)",
                    "Upload Multi-Leaf Batch (up to 12 photos)",
                ],
                horizontal=False,
            )
            field_mode = st.checkbox("Enable Wild-Field Leaf Isolation + TTA", value=False, key="zone_field_mode")
            field_adapter = st.checkbox("Use Single-Site Field-Adapted Head", value=True, key="zone_field_adapter")
        with c_wx1:
            temp_c = st.slider("Plot Temp (°C)", 5.0, 42.0, 24.0, 0.5, key="z_temp")
        with c_wx2:
            wind_kmh = st.slider("Plot Wind (km/h)", 0.0, 25.0, 5.5, 0.5, key="z_wind")
        with c_wx3:
            rain_prob = st.slider("4h Rain Prob (%)", 0.0, 100.0, 10.0, 5.0, key="z_rain")

    weather_data = {
        "source": "manual",
        "temperature_c": temp_c,
        "relative_humidity_pct": 65.0,
        "wind_speed_kmh": wind_kmh,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": rain_prob,
        "forecast_total_rain_mm": 0.0,
    }

    sector_inputs: list[tuple[str, bytes, str]] = []
    if scan_mode.startswith("Single-Site"):
        plot_dir = repo_root / "app" / "assets" / "real_field_plot"
        split_file = repo_root / "data" / "field_collection" / "field_grouped_split.json"
        raw_dir = repo_root / "data" / "field_collection" / "raw" / "dataset"
        loaded_from_plot = False
        if plot_dir.is_dir():
            plot_files = sorted(plot_dir.glob("*.jpeg"))[:12]
            for sec, fpath in zip(SECTORS_3X4, plot_files):
                clean_name = fpath.name.split("_", 1)[1] if "_" in fpath.name else fpath.name
                sector_inputs.append((sec, fpath.read_bytes(), f"{clean_name} (unseen)"))
                loaded_from_plot = True
        elif split_file.is_file() and raw_dir.is_dir():
            import json as _json
            split_obj = _json.loads(split_file.read_text(encoding="utf-8"))
            unseen_list = list(split_obj.get("splits", {}).get("field_test", []))[:12]
            for sec, fname in zip(SECTORS_3X4, unseen_list):
                fpath = raw_dir / fname
                if fpath.is_file():
                    sector_inputs.append((sec, fpath.read_bytes(), f"{fname} (unseen)"))
                    loaded_from_plot = True
        if not loaded_from_plot:
            fallback_cycle = [
                "05_real_indian_field_seedling.jpg",
                "06_real_indian_field_seedling_2.jpg",
            ]
            for idx, sec in enumerate(SECTORS_3X4):
                fname = fallback_cycle[idx % len(fallback_cycle)]
                p = preset_dir / fname
                if p.is_file():
                    sector_inputs.append((sec, load_preset_bytes(preset_dir, fname), fname))
    elif scan_mode.startswith("Simulated"):
        for sec, fname in DEFAULT_PLOT_SCENARIOS:
            p = preset_dir / fname
            if p.is_file():
                sector_inputs.append((sec, load_preset_bytes(preset_dir, fname), fname))
    else:
        uploads = st.file_uploader(
            "Upload up to 12 sector leaf images (assigned cleanly across A1–C4)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        if not uploads:
            st.info("Upload leaf photos above or switch back to one of the demonstration plot modes.")
            render_honest_statement()
            return
        for idx, up in enumerate(uploads[:12]):
            sector_inputs.append((SECTORS_3X4[idx], up.getvalue(), up.name))

    records: list[dict[str, Any]] = []
    sector_thumbs: list[tuple[str, bytes, str, str, float]] = []
    baseline_false_alarms = 0
    for sec, b_data, fname in sector_inputs:
        res = pipeline.run_bytes(
            b_data,
            filename=fname,
            weather_data=weather_data,
            field_mode=field_mode,
            use_field_adapter=field_adapter,
        )
        fa_info = getattr(res, "field_adapter_info", {}) or {}
        if fa_info.get("available") and (
            not fa_info.get("baseline_reliable")
            or (
                scan_mode.startswith("Single-Site")
                and fa_info.get("baseline_class") != "Tomato___healthy"
            )
        ):
            baseline_false_alarms += 1
        crop_res = getattr(res, "crop_result", None)
        crop_str = (
            f"{crop_res.name} ({crop_res.confidence*100:.0f}%)"
            if crop_res is not None
            else "Bypassed"
        )
        action = res.decision.action if res.decision else "Expert verification"
        top_cls = res.top_predictions[0]["class_name"] if res.top_predictions else (f"Blocked ({crop_res.name})" if crop_res else "Rejected / None")
        top_conf = res.top_predictions[0]["probability"] * 100.0 if res.top_predictions else 0.0
        area_pct = res.severity.affected_area_pct if res.severity else 0.0
        sector_thumbs.append((sec, b_data, top_cls.replace("___", " — "), action, area_pct))
        records.append({
            "Sector": sec,
            "Row": sec[0],
            "Col": int(sec[1:]),
            "Sample": fname,
            "Crop Gate": crop_str,
            "Action": action,
            "Relay": "WATER PULSE ON" if (res.relay and res.relay.pump_on) else "SAFE OFF",
            "Predicted Class": top_cls.replace("___", " — "),
            "Confidence (%)": round(top_conf, 1),
            "Rough HSV Area (%)": round(area_pct, 2),
        })

    df = pd.DataFrame(records)
    total_zones = len(df)
    intervene_count = int((df["Action"] == "Consider intervention").sum())
    avoided_count = total_zones - intervene_count
    savings_pct = (100.0 * avoided_count / max(total_zones, 1))

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Scanned Plot Sectors", str(total_zones), "Grid zones evaluated in memory")
    with k2:
        render_kpi_card("Targeted Spray Zones", f"{intervene_count} / {total_zones}", "Relay permitted ONLY here")
    with k3:
        render_kpi_card("Blanket Spray Avoided", f"{savings_pct:.1f}%", "Spot-only vs. full-plot uniform spray")
    with k4:
        review_cnt = int(df["Action"].isin(["Expert verification", "Delay and reassess"]).sum())
        render_kpi_card("Abstained / Held Zones", str(review_cnt), "Safety-gated by OOD / Quality / Weather")

    if scan_mode.startswith("Single-Site") and baseline_false_alarms > 0:
        if field_adapter:
            st.success(
                f"Single-Site Adaptation Impact: Unadapted PlantVillage baseline false-alarmed on "
                f"{baseline_false_alarms} / {total_zones} cracked-soil zones. With the Soil-Debiased Adapter + Crop Gate ON, "
                f"unnecessary spray triggers dropped to {intervene_count} / {total_zones} and abstained false alarms to {review_cnt}."
            )
        else:
            st.warning(
                f"Lab-Only Baseline Active: {review_cnt} / {total_zones} cracked-soil seedling zones failed/abstained "
                f"due to soil domain shift. Check 'Use Single-Site Field-Adapted Head' above to enable field adaptation."
            )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    c_map, c_tbl = st.columns([1.05, 1.25], gap="large")
    with c_map:
        with st.container(border=True):
            st.subheader("Spatial Prescription Grid (A1–C4)")
            color_scale = alt.Scale(
                domain=["Consider intervention", "No spray / monitor", "Delay and reassess", "Expert verification"],
                range=["#DC2626", "#059669", "#D97706", "#4F46E5"],
            )
            chart = (
                alt.Chart(df)
                .mark_rect(cornerRadius=10, stroke="#FFFFFF", strokeWidth=3)
                .encode(
                    x=alt.X("Col:O", title="Column"),
                    y=alt.Y("Row:O", title="Row"),
                    color=alt.Color(
                        "Action:N",
                        scale=color_scale,
                        legend=alt.Legend(orient="bottom", columns=2, labelLimit=260),
                    ),
                    tooltip=["Sector", "Crop Gate", "Action", "Predicted Class", "Confidence (%)", "Rough HSV Area (%)", "Relay"],
                )
                .properties(height=320)
            )
            text = (
                alt.Chart(df)
                .mark_text(baseline="middle", fontWeight="bold", fontSize=13, color="#FFFFFF")
                .encode(x="Col:O", y="Row:O", text="Sector:N")
            )
            st.altair_chart(chart + text, use_container_width=True)

    with c_tbl:
        with st.container(border=True):
            st.subheader("Sector-Level Decision Ledger")
            st.dataframe(df.drop(columns=["Row", "Col"]), use_container_width=True, height=320)

    if sector_thumbs:
        with st.expander("Scanned Sector Field Photos (A1–C4 Visual Strip)", expanded=True):
            cols_thumb = st.columns(4, gap="small")
            for idx, (sec, b_data, cls_lbl, act_lbl, area_val) in enumerate(sector_thumbs[:12]):
                with cols_thumb[idx % 4]:
                    st.image(b_data, width="stretch")
                    st.caption(f"**{sec}**: {cls_lbl} | {area_val:.1f}% HSV | {act_lbl}")

    render_honest_statement()
