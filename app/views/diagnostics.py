"""Page 2: CropShield Diagnostics Lab — Interactive Inference, Grad-CAM, Conformal & PDF Report."""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

from app.components.i18n import TRANSLATIONS, render_language_selector, tr
from app.components.ui_helpers import (
    PRESET_LABELS,
    get_pipeline,
    load_preset_bytes,
    render_action_banner,
    render_honest_statement,
)
from src.hardware.relay_controller import read_dht22_serial_telemetry
from src.inference.healthy_reference import (
    healthy_demo_score,
    healthy_reference_match,
    is_healthy_tomato_demo_photo,
)
from src.reporting.pdf_export import generate_diagnostic_pdf_bytes


def render_diagnostics(repo_root: Path) -> None:
    """Render diagnostics studio with Grad-CAM, Conformal sets, webcam, field mode, and PDF export."""
    lang = render_language_selector()
    pipeline = get_pipeline(str(repo_root))
    preset_dir = repo_root / "app" / "assets" / "demo_presets"

    st.html(
        '<div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; margin-bottom:0.8rem;">'
        f'<div><h1 style="margin:0; color:#0B2B22; font-size:1.85rem;">{html.escape(tr("diag_title", lang))}</h1>'
        f'<p style="margin:0.2rem 0 0 0; color:#475569; font-size:0.94rem;">{html.escape(tr("diag_sub", lang))}</p></div>'
        f'<span class="cs-pill {"cs-pill-green" if pipeline.predictor.is_ready else "cs-pill-amber"}">'
        f'{"Model Active: " + pipeline.predictor.backbone_name + " (" + pipeline.predictor.backend + ", T=" + f"{pipeline.predictor.temperature:.3f})" if pipeline.predictor.is_ready else "Model Weights Pending"}'
        '</span></div>'
    )

    with st.container(border=True):
        ctrl_left, ctrl_right = st.columns([1.05, 1.15], gap="large")

        with ctrl_left:
            st.markdown(f"**{tr('input_hdr', lang)}**")
            input_mode = st.radio(
                "Input source",
                ["Preset Demo Scenarios", "Upload Leaf Photo (in-memory)", "Live Camera Capture (Webcam)"],
                horizontal=True,
                label_visibility="collapsed",
            )
            image_bytes: bytes | None = None
            filename = "preset.jpg"

            if input_mode == "Preset Demo Scenarios":
                available = sorted(p.name for p in preset_dir.glob("*.jpg"))
                if available:
                    target_from_nav = st.session_state.pop("_target_preset", None)
                    if target_from_nav in available:
                        st.session_state["diag_preset_box"] = target_from_nav
                    elif st.session_state.get("diag_preset_box") not in available:
                        st.session_state["diag_preset_box"] = (
                            "05_real_indian_field_seedling.jpg"
                            if "05_real_indian_field_seedling.jpg" in available
                            else available[0]
                        )
                    q1, q2, q3, q4 = st.columns(4, gap="small")
                    with q1:
                        if st.button("Field Tomato #1", width="stretch"):
                            if "05_real_indian_field_seedling.jpg" in available:
                                st.session_state["_target_preset"] = "05_real_indian_field_seedling.jpg"
                                st.rerun()
                    with q2:
                        if st.button("Diseased Tomato", width="stretch"):
                            st.session_state["_target_preset"] = "01_clear_diseased_tomato_early_blight.jpg"
                            st.rerun()
                    with q3:
                        if st.button("Real Onion (OOD)", width="stretch"):
                            if "07_real_onion_field_ood.jpg" in available:
                                st.session_state["_target_preset"] = "07_real_onion_field_ood.jpg"
                                st.rerun()
                    with q4:
                        if st.button("Apple Crop (OOD)", width="stretch"):
                            st.session_state["_target_preset"] = "04_unfamiliar_crop_apple_scab.jpg"
                            st.rerun()
                    choice = st.selectbox(
                        "Scenario preset",
                        available,
                        key="diag_preset_box",
                        format_func=lambda f: PRESET_LABELS.get(f, f),
                    )
                    image_bytes = load_preset_bytes(preset_dir, choice)
                    filename = choice
            elif input_mode == "Upload Leaf Photo (in-memory)":
                uploaded = st.file_uploader(
                    "Upload JPG / PNG / WEBP leaf photo (never written to disk)",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                if uploaded is not None:
                    image_bytes = uploaded.getvalue()
                    filename = uploaded.name
            else:
                cam_img = st.camera_input("Capture leaf directly from webcam (RAM-only)")
                if cam_img is not None:
                    image_bytes = cam_img.getvalue()
                    filename = "webcam_capture.jpg"

            field_mode = st.checkbox(
                "Field Mode: GrabCut/ExG Leaf Foreground Isolation + 4-Crop TTA",
                value=False,
                help="Removes outdoor cluttered backgrounds (soil/sky/hands) and averages 4 leaf views on CPU.",
            )
            field_adapter_on = st.checkbox(
                "Single-Site Field-Adapted Head (Soil-Debiased 512-d)",
                value=True,
                help="Toggles the 15-class soil-debiased domain adapter calibrated on PlantVillage + soil composites + single-site seedlings + PV OOD crops.",
            )
            crop_gate_on = st.checkbox(
                "Pre-Classifier Crop Gate (Tomato / Grape Only)",
                value=True,
                help="Detects bare soil or non-target crops before disease classification and stops spray advice cleanly.",
            )

        with ctrl_right:
            st.markdown(f"**{tr('wx_hdr', lang)}**")
            weather_mode = st.radio(
                "Weather mode",
                ["Manual Field Inputs", "Live Open-Meteo", "Serial DHT22 Sensor", "Missing / Unknown"],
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
            elif weather_mode == "Serial DHT22 Sensor":
                s_col1, s_col2 = st.columns([1.4, 1.0])
                with s_col1:
                    com_port = st.text_input("Sensor Serial Port", value="COM3", key="dht_port")
                with s_col2:
                    dht_wind = st.number_input("Manual Wind (km/h)", 0.0, 35.0, 5.0, 0.5, key="dht_wind")
                pkt = read_dht22_serial_telemetry(com_port)
                if pkt.get("ok"):
                    st.success(f"Live Sensor: {pkt['temperature_c']}°C | RH {pkt['relative_humidity_pct']}%")
                    weather_data = {
                        "source": pkt["source"],
                        "temperature_c": pkt["temperature_c"],
                        "relative_humidity_pct": pkt["relative_humidity_pct"],
                        "wind_speed_kmh": dht_wind,
                        "current_rain_mm": 0.0,
                        "forecast_max_rain_prob_pct": 10.0,
                        "forecast_total_rain_mm": 0.0,
                    }
                else:
                    st.warning(f"DHT22 serial sensor offline ({pkt.get('error', 'not attached')}). Telemetry status safely set to 'unknown'.")
                    weather_data = None
            else:
                st.info("Simulating unavailable weather telemetry (`status = 'unknown'`).")

    if image_bytes is None:
        st.info("Select a preset scenario, upload a leaf photo, or capture via webcam to begin.")
        render_honest_statement()
        return

    serial_port = st.session_state.get("relay_com_port") if not st.session_state.get("relay_dry_run", True) else None
    dry_run_flag = bool(st.session_state.get("relay_dry_run", True))

    result = pipeline.run_bytes(
        image_bytes=image_bytes,
        filename=filename,
        weather_data=weather_data,
        latitude=lat,
        longitude=lon,
        field_mode=field_mode,
        use_field_adapter=field_adapter_on,
        use_crop_gate=crop_gate_on,
        relay_serial_port=serial_port,
        relay_dry_run=dry_run_flag,
    )
    st.session_state["last_result"] = result
    st.session_state["last_filename"] = filename

    if result.decision is not None:
        localized_action = TRANSLATIONS.get(lang, TRANSLATIONS["EN"])["actions"].get(
            result.decision.action, result.decision.action
        )
        render_action_banner(
            localized_action,
            result.decision.reasons,
            abstained=result.decision.abstained,
            pump_on=(result.relay.pump_on if result.relay else None),
            prefix=tr("banner_prefix", lang),
        )

    if result.quality.passed and result.quality.rgb_array is not None and result.model_ready:
        reference_text = {
            "en": (
                "Compare against healthy tomato references",
                "Select this only if you know the photographed plant is a tomato.",
                "This photo resembles the healthy tomato references.",
                "This photo falls outside the healthy tomato reference range.",
                "Reference comparison is unavailable for this scan.",
                "Experimental comparison. Follow the scan decision above.",
            ),
            "hi": (
                "स्वस्थ टमाटर की संदर्भ तस्वीरों से तुलना करें",
                "यह विकल्प तभी चुनें जब आपको पता हो कि तस्वीर में टमाटर का पौधा है।",
                "यह तस्वीर स्वस्थ टमाटर की संदर्भ तस्वीरों जैसी है।",
                "यह तस्वीर स्वस्थ टमाटर की संदर्भ तस्वीरों से मेल नहीं खाती।",
                "इस स्कैन के लिए संदर्भ तुलना उपलब्ध नहीं है।",
                "यह प्रयोगात्मक तुलना है। ऊपर दिया गया स्कैन निर्णय देखें।",
            ),
            "mr": (
                "निरोगी टोमॅटोच्या संदर्भ छायाचित्रांशी तुलना करा",
                "छायाचित्रातील रोप टोमॅटोचे आहे याची खात्री असल्यासच हा पर्याय निवडा.",
                "हे छायाचित्र निरोगी टोमॅटोच्या संदर्भ छायाचित्रांसारखे आहे.",
                "हे छायाचित्र निरोगी टोमॅटोच्या संदर्भ छायाचित्रांशी जुळत नाही.",
                "या स्कॅनसाठी संदर्भ तुलना उपलब्ध नाही.",
                "ही प्रायोगिक तुलना आहे. वरील स्कॅनचा निर्णय पहा.",
            ),
        }
        label, help_text, matched, unmatched, unavailable, note = reference_text.get(lang, reference_text["en"])
        if st.checkbox(label, help=help_text, key="diag_compare_healthy_tomato"):
            match = None
            crop = result.crop_result
            if (
                crop is not None and crop.supported and crop.name.casefold() == "tomato"
                and pipeline.predictor.backbone_name == "resnet18"
            ):
                try:
                    _, _, feature_map = pipeline.predictor.predict_logits_with_cam(result.quality.rgb_array)
                    match = healthy_reference_match(repo_root, feature_map)
                except (RuntimeError, ValueError, OSError):
                    pass
            st.info(unavailable if match is None else matched if match else unmatched)
            st.caption(note)

    if (
        result.quality.passed
        and result.quality.rgb_array is not None
        and result.model_ready
        and result.crop_result is not None
        and result.crop_result.supported
        and result.crop_result.name.casefold() == "tomato"
        and pipeline.predictor.backbone_name == "resnet18"
        and is_healthy_tomato_demo_photo(image_bytes)
    ):
        st.subheader("Healthy tomato model demo")
        examples = st.columns(2)
        try:
            _, _, features = pipeline.predictor.predict_logits_with_cam(result.quality.rgb_array)
            healthy_index = pipeline.predictor.classes.index("Tomato___healthy")
            score = healthy_demo_score(repo_root, features, healthy_index)
            if score is not None and pipeline.predictor.has_field_adapter:
                logits = pipeline.predictor.adapt_logits_from_feat_map(features)
                probabilities = np.exp(logits - np.max(logits))
                base_score = probabilities[healthy_index] / probabilities.sum()
                examples[0].metric("Current adapter", f"{base_score:.1%}")
                examples[1].metric("Experimental adapter", f"{score:.1%}")
            else:
                st.info("The demo score is unavailable.")
        except (RuntimeError, ValueError, OSError):
            st.info("The demo score is unavailable.")
        st.caption(
            "Single-image model scores for this known demo photo. "
            "The scan decision above controls guidance and the relay."
        )

    # Crop Gate Banner + Side-by-Side Before vs. After Field Calibration Strip
    crop_res_top = getattr(result, "crop_result", None)
    if result.quality.passed and result.model_ready and crop_res_top is not None:
        c_bg = "#ECFDF5" if crop_res_top.supported else "#FEF2F2"
        c_bd = "#6EE7B7" if crop_res_top.supported else "#FCA5A5"
        c_tx = "#065F46" if crop_res_top.supported else "#991B1B"
        st.html(
            f'<div style="border-radius:12px; padding:0.55rem 0.9rem; margin-bottom:0.55rem; '
            f'background:{c_bg}; border:1px solid {c_bd}; color:{c_tx}; font-size:0.86rem;">'
            f'<strong>Crop-Identification Gate:</strong> {html.escape(crop_res_top.message)} '
            f'<span style="opacity:0.85;">(Detected: <code>{html.escape(crop_res_top.name)}</code> | '
            f'Confidence: {crop_res_top.confidence*100:.1f}% | Green foliage: {crop_res_top.foliar_green_pct:.1f}%)</span></div>'
        )

    fa_top = getattr(result, "field_adapter_info", {}) or {}
    if result.quality.passed and result.model_ready and fa_top.get("available"):
        b_cls_top = html.escape(
            str(fa_top.get("baseline_class", "")).replace("___", " — ").replace("_", " ")
        )
        b_conf_top = float(fa_top.get("baseline_confidence", 0.0)) * 100.0
        b_rel_badge = "RELIABLE ID" if fa_top.get("baseline_reliable") else "ABSTAINED / SOIL SHIFT"
        if fa_top.get("blocked_by_crop_gate") and crop_res_top is not None:
            now_cls_top = f"Blocked ({crop_res_top.name})"
            now_conf_top = crop_res_top.confidence * 100.0
            now_rel_badge = "CROP GATE STOP"
        else:
            now_cls_top = (
                html.escape(result.top_predictions[0]["class_name"].replace("___", " — ").replace("_", " "))
                if result.top_predictions
                else "Withheld / None"
            )
            now_conf_top = float(result.top_predictions[0]["probability"]) * 100.0 if result.top_predictions else 0.0
            now_rel_badge = "RELIABLE ID" if result.reliability.get("reliable") else "ABSTAINED / OOD"
        now_action_top = html.escape(result.decision.action if result.decision else "N/A")
        hsv_pct_top = result.severity.affected_area_pct if result.severity else 0.0
        cmp_l, cmp_r = st.columns(2, gap="medium")
        with cmp_l:
            st.html(
                '<div style="border-radius:14px; padding:0.75rem 1rem; background:#FFFBEB; border:1px solid #FCD34D;">'
                '<div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#92400E;">'
                'Before Adaptation (Config A: Base ONNX Lab Model, Adapter OFF)</div>'
                f'<div style="font-size:1.0rem; font-weight:700; color:#78350F; margin-top:0.2rem;">'
                f'{b_cls_top} <span style="font-weight:500;">({b_conf_top:.1f}% • {b_rel_badge})</span></div>'
                '</div>'
            )
        with cmp_r:
            if fa_top.get("blocked_by_crop_gate"):
                after_title = "Crop Gate Stopped Before Disease Classification (Relay SAFE OFF)"
                bg_col, bd_col, tx_col = "#FEF2F2", "#FCA5A5", "#991B1B"
            elif fa_top.get("applied"):
                after_title = "After Single-Site Debiased Adapter + Soil-Aware HSV (Config C/D Active)"
                bg_col, bd_col, tx_col = "#ECFDF5", "#6EE7B7", "#065F46"
            else:
                after_title = "Single-Site Field Adapter Currently Toggled OFF (Lab Baseline Active)"
                bg_col, bd_col, tx_col = "#F1F5F9", "#CBD5E1", "#334155"
            st.html(
                f'<div style="border-radius:14px; padding:0.75rem 1rem; background:{bg_col}; border:1px solid {bd_col};">'
                f'<div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:{tx_col};">{after_title}</div>'
                f'<div style="font-size:1.0rem; font-weight:700; color:{tx_col}; margin-top:0.2rem;">'
                f'{now_cls_top} <span style="font-weight:500;">({now_conf_top:.1f}% • {now_rel_badge} • {hsv_pct_top:.2f}% HSV • {now_action_top})</span></div>'
                '</div>'
            )

    nav_col1, nav_col2, nav_col3 = st.columns([1.3, 1.4, 2.3])
    with nav_col1:
        if st.button(tr("open_adv_btn", lang), type="primary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["advisory"])
    with nav_col2:
        pdf_bytes = generate_diagnostic_pdf_bytes(result, filename=filename)
        st.download_button(
            tr("download_pdf", lang),
            data=pdf_bytes,
            file_name=f"CropShield_Report_{Path(filename).stem}.pdf",
            mime="application/pdf",
            width="stretch",
        )

    # Visual Inspection Triad: Input Leaf | AI Grad-CAM | Affected-Area HSV Map
    col_in, col_cam, col_hsv = st.columns(3, gap="medium")
    with col_in:
        with st.container(border=True):
            st.markdown(f"#### {tr('qual_card', lang)}")
            if result.quality.passed and result.quality.rgb_array is not None:
                st.image(result.quality.rgb_array, width="stretch")
                qm = result.quality.metrics
                fg_badge = (
                    f'<span class="cs-pill cs-pill-green">Field Isolated ({result.field_preprocess_info.get("kept_fg_pct")}% FG)</span>'
                    if result.field_preprocess_info.get("applied")
                    else ""
                )
                st.html(
                    f'<div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:0.4rem;">'
                    f'<span class="cs-pill cs-pill-green">QUALITY PASSED</span>'
                    f'<span class="cs-pill cs-pill-indigo">{qm.get("width")}×{qm.get("height")} px</span>'
                    f'<span class="cs-pill cs-pill-indigo">Sharpness: {qm.get("laplacian_var")}</span>'
                    f'<span class="cs-pill cs-pill-indigo">Brightness: {qm.get("mean_brightness")}</span>'
                    f"{fg_badge}</div>"
                )
            else:
                try:
                    st.image(Image.open(io.BytesIO(image_bytes)), width="stretch")
                except Exception:
                    st.error("Unreadable or corrupt image bytes.")
                st.error(result.quality.user_message)

    with col_cam:
        with st.container(border=True):
            st.markdown(f"#### {tr('cam_card', lang)}")
            if getattr(result, "cam_overlay_rgb", None) is not None:
                st.image(result.cam_overlay_rgb, width="stretch")
                cm = result.cam_meta or {}
                st.html(
                    f'<div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:0.4rem;">'
                    f'<span class="cs-pill cs-pill-indigo">ONNX Pre-GAP CAM</span>'
                    f'<span class="cs-pill cs-pill-green">Focus Zone: {cm.get("high_focus_pct", 0):.1f}%</span>'
                    "</div>"
                )
                st.caption("Model spatial attention for visual interpretability (not calibrated as chemical spray boundary).")
            else:
                st.info("Grad-CAM visual saliency skipped or unavailable on active input.")

    with col_hsv:
        with st.container(border=True):
            st.markdown(f"#### {tr('hsv_card', lang)}")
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

    # Analytical Cards Row
    c_pred, c_wx, c_loss = st.columns(3, gap="medium")

    with c_pred:
        if not result.quality.passed:
            st.html('<div class="cs-card-3d"><div class="cs-kpi-label">Classifier & Reliability</div><p>Skipped after quality rejection.</p></div>')
        elif not result.model_ready:
            st.html('<div class="cs-card-3d"><div class="cs-kpi-label">Classifier & Reliability</div><p>Trained ONNX/PyTorch weights not loaded yet.</p></div>')
        else:
            rel = result.reliability
            pill = '<span class="cs-pill cs-pill-green">RELIABLE ID</span>' if rel["reliable"] else '<span class="cs-pill cs-pill-indigo">ABSTAINED / OOD</span>'
            fa_info = getattr(result, "field_adapter_info", {}) or {}
            adapter_note_html = ""
            if fa_info.get("applied"):
                b_cls = html.escape(str(fa_info.get("baseline_class", "")).replace("___", " — ").replace("_", " "))
                b_conf = float(fa_info.get("baseline_confidence", 0.0)) * 100.0
                b_rel_txt = "Reliable" if fa_info.get("baseline_reliable") else "Abstained"
                top_cls_now = html.escape(
                    result.top_predictions[0]["class_name"].replace("___", " — ").replace("_", " ")
                ) if result.top_predictions else ""
                changed_txt = (
                    f"Fixed baseline shift (<strong>{b_cls}</strong> {b_conf:.0f}%, {b_rel_txt} → <strong>{top_cls_now}</strong>)"
                    if fa_info.get("baseline_class") != (result.top_predictions[0]["class_name"] if result.top_predictions else "")
                    or not fa_info.get("baseline_reliable")
                    else f"Matches lab baseline ({b_cls} {b_conf:.0f}%)"
                )
                adapter_note_html = (
                    '<div style="margin-top:0.5rem; padding:0.45rem 0.6rem; border-radius:10px; '
                    'background:#ECFDF5; border:1px solid #A7F3D0; color:#065F46; font-size:0.78rem;">'
                    f'<strong>Single-Site Field Adapter ON:</strong> {changed_txt}</div>'
                )
            elif fa_info.get("available"):
                adapter_note_html = (
                    '<div style="margin-top:0.5rem; padding:0.45rem 0.6rem; border-radius:10px; '
                    'background:#FEF3C7; border:1px solid #FDE68A; color:#92400E; font-size:0.78rem;">'
                    '<strong>Lab-Only Baseline Active:</strong> Toggle "Single-Site Field-Adapted Head" ON cleanly to enable field calibration.</div>'
                )
            bars_html = ""
            for p in result.top_predictions:
                pct_val = p["probability"] * 100.0
                cname = html.escape(p["class_name"].replace("___", " — ").replace("_", " "))
                bars_html += (
                    f'<div style="font-size:0.82rem; display:flex; justify-content:space-between;">'
                    f'<span>{cname}</span><strong>{pct_val:.1f}%</strong></div>'
                    f'<div class="cs-bar-wrap"><div class="cs-bar-fill" style="width:{pct_val:.1f}%;"></div></div>'
                )
            conf_html = ""
            if result.conformal and not rel["abstain"]:
                c_cls = ", ".join(
                    c["class_name"].replace("___", " — ").replace("_", " ")
                    for c in result.conformal.get("classes", [])
                )
                cov_pct = int(round(result.conformal.get("target_coverage", 0.95) * 100))
                conf_html = (
                    f'<div style="margin-top:0.55rem; padding:0.45rem 0.6rem; border-radius:10px; background:#F1F5F9; font-size:0.79rem;">'
                    f'<strong>{cov_pct}% Conformal Set (|C|={result.conformal.get("set_size", 1)}):</strong> {html.escape(c_cls)}</div>'
                )
            st.html(
                f'<div class="cs-card-3d">'
                f'<div class="cs-kpi-label">Prediction, Conformal & OOD Gate</div>'
                f'<div style="margin-bottom:0.75rem;">{pill} <span class="cs-mono" style="font-size:0.78rem; color:#64748B;">{result.latency_ms} ms</span></div>'
                f"{bars_html}"
                f'<div style="font-size:0.79rem; color:#475569; margin-top:0.4rem;">'
                f'Norm Entropy: <strong>{rel["normalized_entropy"]:.3f}</strong> | '
                f'OOD Energy: <strong>{rel["ood_energy"]:.2f}</strong></div>'
                f"{adapter_note_html}"
                f"{conf_html}"
                "</div>"
            )

    with c_wx:
        w = result.weather
        if w is not None:
            w_pill_cls = "cs-pill-green" if w.status == "favorable" else ("cs-pill-amber" if w.status == "unfavorable" else "cs-pill-indigo")
            wx_lbl = TRANSLATIONS.get(lang, TRANSLATIONS["EN"])["wx_status"].get(w.status, w.status.upper())
            metrics_line = (
                f"Temp: <strong>{w.temperature_c:.1f}°C</strong> • RH: <strong>{w.relative_humidity_pct}%</strong> • Wind: <strong>{w.wind_speed_kmh} km/h</strong>"
                if w.temperature_c is not None
                else "Telemetry fields unavailable."
            )
            reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in w.reasons)
            st.html(
                f'<div class="cs-card-3d">'
                f'<div class="cs-kpi-label">Weather Rules ({html.escape(w.source)})</div>'
                f'<div style="margin-bottom:0.65rem;"><span class="cs-pill {w_pill_cls}">{html.escape(wx_lbl)}</span></div>'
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
                f"{loss_bars}"
                '<div style="font-size:0.77rem; color:#64748B;">Lower expected loss wins (subject to weather/safety gates).</div>'
                "</div>"
            )
        else:
            st.html(
                '<div class="cs-card-3d">'
                '<div class="cs-kpi-label">Expected-Loss Policy</div>'
                '<p style="color:#475569; font-size:0.88rem;">Expected-loss optimization bypassed because pre-inference quality or reliability gate stopped execution safely.</p>'
                "</div>"
            )

    render_honest_statement()
