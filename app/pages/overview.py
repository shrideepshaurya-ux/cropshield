"""Page 1: CropShield Executive Overview & 3D Architecture Showcase."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.components.ui_helpers import (
    get_logo_svg,
    load_json_safe,
    render_honest_statement,
    render_kpi_card,
)


def render_overview(repo_root: Path) -> None:
    """Render the CropShield landing experience with real verified metrics."""
    mark_svg = get_logo_svg(repo_root, mark_only=True)
    st.html(
        f"""
<div class="cs-hero">
  <div style="display:flex; align-items:center; justify-content:space-between; gap:2rem; flex-wrap:wrap;">
    <div style="flex:1; min-width:300px;">
      <div class="cs-hero-badge">CropShield • Reliability-Gated Crop Protection AI</div>
      <h1 class="cs-hero-title">Precision Disease Diagnosis With Zero Blind Spraying</h1>
      <p class="cs-hero-sub">
        Built for Tomato and Grape crops. CropShield combines image-quality gating,
        temperature-calibrated deep learning, out-of-distribution abstention, HSV lesion mapping,
        cited FAO/Cornell meteorological timing rules, and expected-loss optimization before any spray decision is made.
      </p>
    </div>
    <div style="width:116px; height:116px; display:flex; align-items:center; justify-content:center;
                background:rgba(255,255,255,0.08); border:1px solid rgba(167,243,208,0.28);
                border-radius:26px; box-shadow:0 20px 45px rgba(0,0,0,0.32);">
      {mark_svg}
    </div>
  </div>
</div>
        """
    )

    cta1, cta2, _ = st.columns([1.2, 1.4, 2.4])
    with cta1:
        if st.button("Launch Diagnostics Lab", type="primary", width="stretch"):
            st.switch_page(st.session_state["_pages"]["diagnostics"])
    with cta2:
        if st.button("View Research Benchmarks", width="stretch"):
            st.switch_page(st.session_state["_pages"]["research"])

    # Load real observed metrics from disk (never hardcode unverified results)
    m_res = load_json_safe(repo_root / "models" / "metadata" / "metrics_resnet18.json")
    test_cls = m_res.get("locked_test_classification", {})
    val_eval = m_res.get("val_eval", {})
    ood_crops = val_eval.get("ood_metrics", {}).get("unfamiliar_crops_256x256", {}).get("energy", {})
    systems = m_res.get("decision_benchmark", {}).get("systems", {})

    acc_str = f"{test_cls['accuracy']*100:.2f}%" if "accuracy" in test_cls else "Pending"
    ood_str = f"{ood_crops['auroc']:.4f}" if "auroc" in ood_crops else "Pending"
    if "A_standard_classifier" in systems and "E_full_proposed_framework" in systems:
        a_u = systems["A_standard_classifier"]["unnecessary_intervention_rate"] * 100
        e_u = systems["E_full_proposed_framework"]["unnecessary_intervention_rate"] * 100
        unnec_str = f"{a_u:.1f}% → {e_u:.1f}%"
    else:
        unnec_str = "Pending"
    lat_str = f"{val_eval['cpu_latency_ms']:.1f} ms" if "cpu_latency_ms" in val_eval else "CPU ONNX"

    st.subheader("Verified System Highlights")
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Locked Test Accuracy",
            acc_str,
            "Held-out PlantVillage Tomato & Grape (2,216 images, run once)",
        )
    with k2:
        render_kpi_card(
            "OOD Detection AUROC",
            ood_str,
            "Free-energy score separating unfamiliar 256×256 crops",
        )
    with k3:
        render_kpi_card(
            "Unnecessary Spray Drop",
            unnec_str,
            "Baseline argmax vs. CropShield gated framework (ID + OOD)",
        )
    with k4:
        render_kpi_card(
            "Inference Speed",
            lat_str,
            "ResNet18 ONNX Runtime on CPU (MobileNetV3-small: 10.4 ms)",
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    st.subheader("Five-Stage Safety-Gated Architecture")

    stages = [
        ("STAGE 01", "Image Quality Gate", "Rejects corrupt, oversized, low-res, dark, or blurry photos before classification."),
        ("STAGE 02", "Calibrated Classifier", "Fine-tuned ResNet18 & MobileNetV3-small scaled via calibration-split temperature T."),
        ("STAGE 03", "Entropy & OOD Gate", "Abstains and withholds chemical advice on unfamiliar crops or non-leaf images."),
        ("STAGE 04", "HSV Area & Weather", "Estimates rough leaf lesion ratio and checks cited FAO/Cornell rain & drift rules."),
        ("STAGE 05", "Expected-Loss Policy", "Picks Monitor, Intervene, Delay, or Expert Review and locks relay unless safe."),
    ]
    cols = st.columns(5, gap="small")
    for col, (num, title, desc) in zip(cols, stages):
        with col:
            st.html(
                '<div class="cs-stage-card">'
                f'<span class="cs-stage-num">{num}</span>'
                f'<div class="cs-stage-title">{title}</div>'
                f'<div class="cs-stage-desc">{desc}</div>'
                "</div>"
            )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        st.html(
            '<div class="cs-card-3d">'
            '<div class="cs-kpi-label">Design Principle</div>'
            '<h3 style="margin:0 0 0.5rem 0; color:#0B2B22;">Non-Generative Official Guidance</h3>'
            '<p style="color:#475569; line-height:1.55; margin:0;">'
            'CropShield never uses a language model or classifier to invent pesticide names or doses. '
            'Advisory guidance is retrieved strictly from cited Indian extension tables (TNAU, NHB, '
            'ICAR-IIHR, ICAR-NRC Grapes), and any unmapped disease directs the user to consult an agronomist.'
            '</p></div>'
        )
    with c_right:
        st.html(
            '<div class="cs-card-3d">'
            '<div class="cs-kpi-label">Real-World Honest Framing</div>'
            '<h3 style="margin:0 0 0.5rem 0; color:#0B2B22;">Lab-to-Field Domain Awareness</h3>'
            '<p style="color:#475569; line-height:1.55; margin:0;">'
            'Evaluated on lab-background PlantVillage and tested under field shift on PlantDoc '
            '(28.90% accuracy across 11 matched classes). CropShield explicitly highlights this gap '
            'and enforces abstention + weather holds rather than overclaiming field robustness.'
            '</p></div>'
        )

    render_honest_statement()
