"""Page 2: CropShield Diagnostics Lab — Uncrowded Interactive Inference Workspace."""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from app.components.ui_helpers import (
    PRESET_LABELS,
    get_pipeline,
    load_preset_bytes,
    render_action_banner,
    render_honest_statement,
)


def render_diagnostics(repo_root: Path) -> None:
    """Render clean two-column diagnostics studio without clutter."""
    pipeline = get_pipeline(str(repo_root))
    preset_dir = repo_root / "app" / "assets" / "demo_presets"

    st.html(
        '<div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; margin-bottom:0.8rem;">'
        '<div><h1 style="margin:0; color:#0B2B22; font-size:1.85rem;">Diagnostics Lab</h1>'
        '<p style="margin:0.2rem 0 0 0; color:#475569; font-size:0.94rem;">'
        'Upload a Tomato or Grape leaf image (processed strictly in memory) or select a preset test scenario.'
        '</p></div>'
        f'<span class="cs-pill {"cs-pill-green" if pipeline.predictor.is_ready else "cs-pill-amber"}">'
        f'{"Model Active: " + pipeline.predictor.backbone_name + " (" + pipeline.predictor.backend + ", T=" + f"{pipeline.predictor.temperature:.3f})" if pipeline.predictor.is_ready else "Model Weights Pending"}'
        '</span></div>'
    )

    # Clean Horizontal Control Bar (Replaces cramped sidebar widgets)
    with st.container(border=True):
        ctrl_left, ctrl_right = st.columns([1.05, 1.15], gap="large")

        with ctrl_left:
            st.markdown("**1. Leaf Image Input**")
            input_mode = st.radio(
                "Input source",
                ["Preset Demo Scenarios", "Upload Leaf Photo (in-memory)"],
                horizontal=True,
                label_visibility="collapsed",
            )
            image_bytes: bytes | None = None
            filename = "preset.jpg"

            if input_mode == "Preset Demo Scenarios":
                available = sorted(p.name for p in preset_dir.glob("*.jpg"))
                if available:
                    choice = st.selectbox(
                        "Scenario preset",
                        available,
                        format_func=lambda f: PRESET_LABELS.get(f, f),
                    )
                    image_bytes = load_preset_bytes(preset_dir, choice)
                    filename = choice
            else:
                uploaded = st.file_uploader(
                    "Upload JPG / PNG / WEBP leaf photo (never written to disk)",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                if uploaded is not None:
                    image_bytes = uploaded.getvalue()
                    filename = uploaded.name

        with ctrl_right:
            st.markdown("**2. Field Meteorological Context**")
            weather_mode = st.radio(
                "Weather mode",
                ["Manual Field Inputs", "Live Open-Meteo", "Missing / Unknown"],
                horizontal=True,
                label_visibility="collapsed",
            )
            weather_data: dict[str, Any] | None = None
            lat = lon = None
            if weather_mode == "Manual Field Inputs":
                w1, w2, w3 = st.columns(3)
                with w1:
                    temp_c = st.slider("Temp (°C)", 0.0, 45.0, 24.0, 0.5)
                    cur_rain = st.number_input("Rain now (mm)", 0.0, 50.0, 0.0, 0.1)
                with w2:
                    rh_pct = st.slider("Humidity (%)", 10.0, 100.0, 65.0, 1.0)
                    fc_prob = st.slider("4h Rain Prob (%)", 0.0, 100.0, 10.0, 5.0)
                with w3:
                    wind_kmh = st.slider("Wind (km/h)", 0.0, 35.0, 5.5, 0.5)
                    fc_rain = st.number_input("4h Rain (mm)", 0.0, 50.0, 0.0, 0.1)
                weather_data = {
                    "source": "manual",
                    "temperature_c": temp_c,
                    "relative_humidity_pct": rh_pct,
                    "wind_speed_kmh": wind_kmh,
                    "current_rain_mm": cur_rain,
                    "forecast_max_rain_prob_pct": fc_prob,
                    "forecast_total_rain_mm": fc_rain,
                }
            elif weather_mode == "Live Open-Meteo":
                c_lat, c_lon = st.columns(2)
                with c_lat:
                    lat = st.number_input("Latitude", -90.0, 90.0, 18.5204, format="%.4f")
                with c_lon:
                    lon = st.number_input("Longitude", -180.0, 180.0, 73.8567, format="%.4f")
            else:
                st.info("Simulating unavailable weather telemetry (`status = 'unknown'`).")

    if image_bytes is None:
        st.info("Select a preset scenario or upload a leaf image above to begin analysis.")
        render_honest_statement()
        return

    result = pipeline.run_bytes(
        image_bytes=image_bytes,
        filename=filename,
        weather_data=weather_data,
        latitude=lat,
        longitude=lon,
    )
    st.session_state["last_result"] = result
    st.session_state["last_filename"] = filename

    # Row A: 3D Decision Banner + Next Action Link
    if result.decision is not None:
        render_action_banner(
            result.decision.action,
            result.decision.reasons,
            abstained=result.decision.abstained,
            pump_on=(result.relay.pump_on if result.relay else None),
        )

    nav_col1, nav_col2 = st.columns([1.4, 3.6])
    with nav_col1:
        if st.button("Open Advisory, Dose & Relay →", type="primary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["advisory"])

    # Row B: Visual Inspection Pair
    col_in, col_hsv = st.columns(2, gap="large")
    with col_in:
        with st.container(border=True):
            st.markdown("#### Input Image & Quality Gate")
            if result.quality.passed and result.quality.rgb_array is not None:
                st.image(result.quality.rgb_array, width="stretch")
                qm = result.quality.metrics
                st.html(
                    f'<div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:0.4rem;">'
                    f'<span class="cs-pill cs-pill-green">QUALITY PASSED</span>'
                    f'<span class="cs-pill cs-pill-indigo">{qm.get("width")}×{qm.get("height")} px</span>'
                    f'<span class="cs-pill cs-pill-indigo">Sharpness: {qm.get("laplacian_var")}</span>'
                    f'<span class="cs-pill cs-pill-indigo">Brightness: {qm.get("mean_brightness")}</span>'
                    "</div>"
                )
            else:
                try:
                    st.image(Image.open(io.BytesIO(image_bytes)), width="stretch")
                except Exception:
                    st.error("Unreadable or corrupt image bytes.")
                st.error(result.quality.user_message)

    with col_hsv:
        with st.container(border=True):
            st.markdown("#### Affected-Area HSV Map")
            if result.severity is not None:
                st.image(result.severity.overlay_rgb, width="stretch")
                pct = result.severity.affected_area_pct
                st.html(
                    f'<div style="margin-top:0.4rem;">'
                    f'<div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:700;">'
                    f'<span>Rough Lesion Coverage</span><span>{pct:.2f}%</span></div>'
                    f'<div class="cs-bar-wrap"><div class="cs-bar-fill" style="width:{min(pct, 100.0):.1f}%; background:linear-gradient(90deg,#D97706,#DC2626);"></div></div>'
                    "</div>"
                )
                st.caption(result.severity.disclaimer)
            else:
                st.info("Affected-area segmentation skipped because quality check failed.")

    # Row C: 3 Focused Analytical Cards
    c_pred, c_wx, c_loss = st.columns(3, gap="medium")

    with c_pred:
        if not result.quality.passed:
            st.html('<div class="cs-card-3d"><div class="cs-kpi-label">Classifier & Reliability</div><p>Skipped after quality rejection.</p></div>')
        elif not result.model_ready:
            st.html('<div class="cs-card-3d"><div class="cs-kpi-label">Classifier & Reliability</div><p>Trained ONNX/PyTorch weights not loaded yet.</p></div>')
        else:
            rel = result.reliability
            pill = '<span class="cs-pill cs-pill-green">RELIABLE ID</span>' if rel["reliable"] else '<span class="cs-pill cs-pill-indigo">ABSTAINED / OOD</span>'
            bars_html = ""
            for p in result.top_predictions:
                pct_val = p["probability"] * 100.0
                cname = html.escape(p["class_name"].replace("___", " — ").replace("_", " "))
                bars_html += (
                    f'<div style="font-size:0.82rem; display:flex; justify-content:space-between;">'
                    f'<span>{cname}</span><strong>{pct_val:.1f}%</strong></div>'
                    f'<div class="cs-bar-wrap"><div class="cs-bar-fill" style="width:{pct_val:.1f}%;"></div></div>'
                )
            st.html(
                f'<div class="cs-card-3d">'
                f'<div class="cs-kpi-label">Prediction & OOD Gate</div>'
                f'<div style="margin-bottom:0.75rem;">{pill} <span class="cs-mono" style="font-size:0.78rem; color:#64748B;">{result.latency_ms} ms</span></div>'
                f'{bars_html}'
                f'<div style="font-size:0.79rem; color:#475569; margin-top:0.5rem;">'
                f'Norm Entropy: <strong>{rel["normalized_entropy"]:.3f}</strong> | '
                f'OOD Energy: <strong>{rel["ood_energy"]:.2f}</strong></div>'
                "</div>"
            )

    with c_wx:
        w = result.weather
        if w is not None:
            w_pill_cls = "cs-pill-green" if w.status == "favorable" else ("cs-pill-amber" if w.status == "unfavorable" else "cs-pill-indigo")
            metrics_line = (
                f"Temp: <strong>{w.temperature_c:.1f}°C</strong> • RH: <strong>{w.relative_humidity_pct}%</strong> • Wind: <strong>{w.wind_speed_kmh} km/h</strong>"
                if w.temperature_c is not None
                else "Telemetry fields unavailable."
            )
            reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in w.reasons)
            st.html(
                f'<div class="cs-card-3d">'
                f'<div class="cs-kpi-label">Weather Rules ({html.escape(w.source)})</div>'
                f'<div style="margin-bottom:0.65rem;"><span class="cs-pill {w_pill_cls}">{html.escape(w.status.upper())}</span></div>'
                f'<p style="font-size:0.85rem; margin:0 0 0.5rem 0;">{metrics_line}</p>'
                f'<ul style="margin:0; padding-left:1.1rem; font-size:0.82rem; color:#475569;">{reasons_li}</ul>'
                "</div>"
            )

    with c_loss:
        losses = result.decision.expected_losses if result.decision else {}
        if losses:
            max_l = max(max(losses.values()), 0.1)
            loss_bars = ""
            for act_name, val in losses.items():
                w_pct = min(100.0 * val / max_l, 100.0)
                is_win = result.decision and act_name == result.decision.action
                bar_col = "#059669" if is_win else "#94A3B8"
                bold_s = "font-weight:700; color:#0B2B22;" if is_win else "color:#475569;"
                loss_bars += (
                    f'<div style="font-size:0.81rem; display:flex; justify-content:space-between; {bold_s}">'
                    f'<span>{html.escape(act_name)}</span><span>{val:.3f}</span></div>'
                    f'<div class="cs-bar-wrap"><div class="cs-bar-fill" style="width:{w_pct:.1f}%; background:{bar_col};"></div></div>'
                )
            st.html(
                '<div class="cs-card-3d">'
                '<div class="cs-kpi-label">Expected-Loss Policy (Illustrative)</div>'
                f'{loss_bars}'
                '<div style="font-size:0.77rem; color:#64748B;">Lower expected loss wins (subject to weather/safety gates).</div>'
                "</div>"
            )
        else:
            st.html(
                '<div class="cs-card-3d">'
                '<div class="cs-kpi-label">Expected-Loss Policy</div>'
                '<p style="font-size:0.86rem; color:#475569;">Expected-loss optimization bypassed because pre-inference quality or reliability gate stopped execution safely.</p>'
                '</div>'
            )

    render_honest_statement()
