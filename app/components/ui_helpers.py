"""Shared UI helpers, localized advisory/weather cards, CSS injection, and cached pipeline loader."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

from app.components.i18n import render_language_selector
from src.advisory.lookup import DOSE_UNAVAILABLE_MSG
from src.decision.policy import ACTION_DELAY, ACTION_EXPERT, ACTION_INTERVENE, ACTION_MONITOR
from src.i18n.catalog import (
    format_ist_window,
    localize_action,
    localize_class,
    localize_crop,
    localize_reason_keys,
    localize_schedule_summary,
    t,
)
from src.inference.pipeline import SprayerPipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "app" / "assets"
META_DIR = REPO_ROOT / "models" / "metadata"

HONEST_STATEMENT = (
    "Offline calibrated evaluation only. Not validated in the field against yield or grower outcomes."
)

PRESET_LABELS: dict[str, str] = {
    "01_clear_diseased_tomato_early_blight.jpg": "preset.01_clear_diseased_tomato_early_blight.jpg",
    "02_healthy_grape.jpg": "preset.02_healthy_grape.jpg",
    "03_blurry_tomato_leaf.jpg": "preset.03_blurry_tomato_leaf.jpg",
    "04_unfamiliar_crop_apple_scab.jpg": "preset.04_unfamiliar_crop_apple_scab.jpg",
    "05_real_indian_field_seedling.jpg": "preset.05_real_indian_field_seedling.jpg",
    "06_real_indian_field_seedling_2.jpg": "preset.06_real_indian_field_seedling_2.jpg",
    "07_real_onion_field_ood.jpg": "preset.07_real_onion_field_ood.jpg",
}


def get_localized_preset_label(filename: str, lang: str) -> str:
    key = PRESET_LABELS.get(filename)
    return t(key, lang) if key else filename


def inject_global_css() -> None:
    css_path = ASSETS_DIR / "styles.css"
    if css_path.is_file():
        css_txt = css_path.read_text(encoding="utf-8")
        style_block = f"<style>{css_txt}</style>"
        st.markdown(style_block, unsafe_allow_html=True)


def render_page_header(title_key: str, sub_key: str, key_suffix: str) -> str:
    """Render shared top page title + subtitle beside the stable language selector."""
    c_title, c_lang = st.columns([5.2, 1.5], vertical_alignment="center")
    with c_lang:
        lang = render_language_selector(key_suffix=key_suffix)
    with c_title:
        st.title(t(title_key, lang))
        st.caption(t(sub_key, lang))
    return lang


@st.cache_resource(show_spinner=False)
def get_pipeline() -> SprayerPipeline:
    return SprayerPipeline(repo_root=REPO_ROOT)


def load_preset_bytes(preset_dir: Path, filename: str) -> bytes:
    path = preset_dir / filename
    return path.read_bytes() if path.is_file() else b""


def load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def run_default_demo_if_empty() -> None:
    """Populate initial demo result if session state has no active diagnostic output yet."""
    if st.session_state.get("last_result") is not None:
        return
    pipe = get_pipeline()
    preset_bytes = load_preset_bytes(ASSETS_DIR / "demo_presets", "01_clear_diseased_tomato_early_blight.jpg")
    if not preset_bytes:
        return
    st.session_state["last_result"] = pipe.run_bytes(
        preset_bytes,
        filename="01_clear_diseased_tomato_early_blight.jpg",
        weather_data={
            "source": "manual",
            "temperature_c": 24.0,
            "relative_humidity_pct": 65.0,
            "wind_speed_kmh": 5.5,
            "current_rain_mm": 0.0,
            "forecast_max_rain_prob_pct": 10.0,
            "forecast_total_rain_mm": 0.0,
        },
        field_mode=False,
        use_field_adapter=False,
        use_crop_gate=True,
        tank_litres=15.0,
    )
    st.session_state["last_filename"] = "01_clear_diseased_tomato_early_blight.jpg"


def render_honest_statement(lang: str = "en") -> None:
    box_html = f'<div class="cs-honest-box">{html.escape(t("common.honest_statement", lang))}</div>'
    st.markdown(box_html, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, sub: str) -> None:
    card_html = (
        '<div class="cs-card-3d">'
        f'<div class="cs-kpi-label">{html.escape(label)}</div>'
        f'<div class="cs-kpi-value">{html.escape(value)}</div>'
        f'<div class="cs-kpi-note">{html.escape(sub)}</div>'
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_action_banner(result: Any, lang: str = "en") -> None:
    decision = getattr(result, "decision", None)
    if decision is None:
        return

    action_en = decision.action
    action_disp = localize_action(action_en, lang, action_key=getattr(decision, "action_key", None))
    cls_map = {
        ACTION_MONITOR: ("cs-action-monitor", "cs-pill-green"),
        ACTION_INTERVENE: ("cs-action-intervene", "cs-pill-red"),
        ACTION_DELAY: ("cs-action-delay", "cs-pill-amber"),
        ACTION_EXPERT: ("cs-action-expert", "cs-pill-indigo"),
    }
    banner_cls, pill_cls = cls_map.get(action_en, ("cs-action-expert", "cs-pill-indigo"))

    relay = getattr(result, "relay", None)
    pump_txt = t("pdf.relay_on", lang) if (relay and relay.pump_on) else t("pdf.relay_off", lang)
    reasons = localize_reason_keys(getattr(decision, "reason_keys", None), decision.reasons, lang)
    reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in reasons[:4])

    banner_html = (
        f'<div class="cs-action-banner {banner_cls}">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">'
        f'<span class="cs-pill {pill_cls}">{html.escape(action_disp)}</span>'
        f'<span style="font-size:0.86rem;font-weight:600;color:#334155;">'
        f'{html.escape(t("pdf.pump_relay", lang))}: {html.escape(pump_txt)}</span>'
        f"</div>"
        f'<ul style="margin:0.2rem 0 0 1.2rem;padding:0;color:#0F172A;font-size:0.93rem;">{reasons_html}</ul>'
        f"</div>"
    )
    st.markdown(banner_html, unsafe_allow_html=True)


def _translate_unit(unit: str, lang: str) -> str:
    m = {"g": "pdf.unit_g", "ml": "pdf.unit_ml", "l": "pdf.unit_l", "acre": "pdf.unit_acre", "hectare": "pdf.unit_hectare"}
    k = m.get((unit or "").strip().lower())
    return t(k, lang) if k else unit


def _translate_label_field(val: str | None, lang: str) -> str:
    s = (val or "").strip()
    if not s or s.upper() == "N/A":
        return t("common.na", lang)
    if "follow" in s.lower() and "label" in s.lower():
        return t("adv.follow_label", lang)
    return s


def _class_field_or_fallback(class_id: str | None, field_name: str, fallback_key: str, lang: str) -> str:
    if class_id:
        key = f"adv_row.{class_id}.{field_name}"
        val = t(key, lang)
        if val != key:
            return val
    return t(fallback_key, lang)


def render_advisory_section(advisory: dict[str, Any], lang: str = "en") -> None:
    """Render official advisory row with strict chemical gating, tank calculator, and disclaimer."""
    status = str(advisory.get("advisory_status", "WITHHELD_ABSTAINED"))
    msg_key = str(advisory.get("message_key", "adv.msg_withheld"))
    msg_params = dict(advisory.get("message_params") or {})
    if "disease" in msg_params and msg_params["disease"]:
        msg_params["disease"] = localize_class(str(msg_params["disease"]), lang)
    if "action" in msg_params and msg_params["action"]:
        msg_params["action"] = localize_action(str(msg_params["action"]), lang)

    status_disp = t(f"adv.status_{status}", lang)
    msg_disp = t(msg_key, lang, **msg_params)
    chem_allowed = bool(advisory.get("chemical_advice_allowed", False))
    dtype = str(advisory.get("disease_type", "unknown"))
    cls_id = advisory.get("predicted_class")
    guidance = advisory.get("guidance")
    qty = dict(advisory.get("quantity") or {})

    banner_line = f"**{status_disp}** — {msg_disp}"
    if chem_allowed:
        st.success(banner_line)
    elif status == "NO_TREATMENT_NEEDED":
        st.info(banner_line)
    else:
        st.warning(banner_line)

    if dtype == "bacterial":
        st.info(t("adv.bacterial_note", lang))
    elif dtype == "viral":
        st.warning(t("adv.viral_no_cure_note", lang))
    elif dtype == "mite" and chem_allowed:
        st.info(t("adv.mite_no_fungicide_note", lang))

    if isinstance(guidance, dict):
        if chem_allowed and qty.get("available"):
            u_disp = _translate_unit(str(qty.get("dose_unit") or ""), lang)
            l_disp = t("pdf.unit_l", lang)
            dmin = qty.get("dose_min_per_litre")
            dmax = qty.get("dose_max_per_litre")
            dose_str = f"{dmin} {u_disp}/{l_disp}" if dmin == dmax else f"{dmin}-{dmax} {u_disp}/{l_disp}"

            tmin = qty.get("tank_product_min")
            tmax = qty.get("tank_product_max")
            tank_str = f"{tmin} {u_disp}" if tmin == tmax else f"{tmin}-{tmax} {u_disp}"

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric(
                    t("adv.active_ing_label", lang),
                    str(guidance.get("active_ingredient", "")),
                    help=str(guidance.get("frac_irac_group", "")),
                )
            with c2:
                st.metric(t("adv.group_label", lang), str(guidance.get("frac_irac_group", "")))
            with c3:
                st.metric(t("adv.dose_per_l_label", lang), dose_str)
            with c4:
                st.metric(t("adv.tank_mix_label", lang, tank=qty.get("tank_litres", 15.0)), tank_str)

            if qty.get("area_calculated"):
                au_disp = _translate_unit(str(qty.get("area_unit", "acre")), lang)
                amin = qty.get("area_product_min")
                amax = qty.get("area_product_max")
                aq_str = f"{amin} {u_disp}" if amin == amax else f"{amin}-{amax} {u_disp}"
                wmin = qty.get("spray_volume_l_min")
                wmax = qty.get("spray_volume_l_max")
                w_str = f"{wmin}" if wmin == wmax else f"{wmin}-{wmax}"
                st.success(f"{t('adv.area_mix_label', lang, area=qty.get('area_value'), unit=au_disp, water=w_str)}: {aq_str}")

            mode_raw = str(guidance.get("mode", "none")).lower()
            max_sp = _translate_label_field(guidance.get("max_applications_per_season"), lang)
            min_int = _translate_label_field(guidance.get("min_interval_days"), lang)
            st.caption(
                f"{t('adv.mode_label', lang)}: {t(f'adv.mode_{mode_raw}', lang)} | "
                f"{t('adv.sprays_label', lang)}: {max_sp} | "
                f"{t('adv.interval_label', lang)}: {min_int}"
            )
        else:
            st.info(t("adv.dose_unavailable", lang) if status == "UNVERIFIED_CONSULT_AGRONOMIST" else t("adv.dose_withheld_action", lang))

        non_chem = _class_field_or_fallback(cls_id, "non_chemical", "adv.pillar_label", lang)
        ppe_txt = _class_field_or_fallback(cls_id, "ppe", "adv.pillar_ppe", lang)
        phi_txt = _class_field_or_fallback(cls_id, "phi", "adv.pillar_phi", lang)
        bee_txt = _class_field_or_fallback(cls_id, "bee_water", "adv.pillar_bees", lang)
        rot_txt = _class_field_or_fallback(cls_id, "rotation", "adv.pillar_rotation", lang)

        st.markdown(f"**{t('adv.non_chem_label', lang)}:** {non_chem}")
        if dtype == "viral":
            vec_txt = _class_field_or_fallback(cls_id, "vector", "common.na", lang)
            st.markdown(f"**{t('adv.vector_label', lang)}:** {vec_txt}")
        st.markdown(f"**{t('adv.phi_label', lang)}:** {phi_txt}")
        st.markdown(f"**{t('adv.ppe_label', lang)}:** {ppe_txt}")
        st.markdown(f"**{t('adv.bee_water_label', lang)}:** {bee_txt}")
        st.markdown(f"**{t('adv.rotation_label', lang)}:** {rot_txt}")

        src_url = str(guidance.get("source_url", ""))
        reg_url = str(guidance.get("registration_check_url", ""))
        ver_dt = str(guidance.get("last_verified_date", ""))
        reg_part = f" | {t('adv.reg_check_label', lang)}: {reg_url}" if reg_url else ""
        st.caption(f"{t('adv.source_label', lang)}: {src_url}{reg_part} | {t('common.last_verified', lang)}: {ver_dt}")

    st.error(t("legal.disclaimer", lang))


def render_spray_windows_card(weather_ctx: Any, lang: str = "en") -> None:
    """Render 48h IST spray timing schedule & manual fallback rules cleanly."""
    if weather_ctx is None:
        st.info(t("wx.win_unavailable", lang))
        return
    sched = getattr(weather_ctx, "spray_schedule", None)
    if sched is None:
        st.info(t("wx.win_unavailable", lang))
        return

    summary_txt = localize_schedule_summary(sched, lang)
    if sched.status == "windows_found" and sched.windows:
        st.success(summary_txt)
        for win in sched.windows:
            w_span = format_ist_window(win.start_iso, win.end_iso, lang)
            metrics_line = t(
                "wx.win_metrics_ok",
                lang,
                wind=f"{win.avg_wind_kmh:.1f}",
                temp=f"{win.avg_temp_c:.1f}",
                rh=f"{win.avg_humidity_pct:.0f}",
                rain_prob=f"{win.max_rain_prob_pct:.0f}",
            )
            st.markdown(f"- **{w_span}** ({t(win.period_key, lang)} | {t('wx.win_outside_bee_hours', lang)}) — {metrics_line}")
    elif sched.status == "no_window":
        st.warning(summary_txt)
    else:
        st.info(summary_txt)
        st.caption(t("diag.manual_rules_title", lang))
        for r_key in sched.manual_rules_keys:
            st.markdown(f"- {t(r_key, lang)}")
