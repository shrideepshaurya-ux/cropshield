"""Phase 6A: Concise 20-30s (<=90 word brief) spoken decision script builder."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    ACTION_INTERVENE,
    ACTION_MONITOR,
)
from src.i18n.catalog import IST, localize_crop, normalize_lang, t

BRIEF_MAX_WORDS = 90
FULL_MAX_WORDS = 165


def _short_spoken_disease(class_id: str, lang: str) -> str:
    """Return short spoken disease name without technical bracket IDs."""
    full_disp = t(f"cls.{class_id}", lang)
    if "(" in full_disp:
        full_disp = full_disp.split("(", 1)[0].strip()
    if "—" in full_disp:
        full_disp = full_disp.split("—", 1)[1].strip()
    return full_disp


def _spell_unit(unit: str, lang: str) -> str:
    u = (unit or "").strip().lower()
    if u == "g":
        return t("voice.unit_grams", lang)
    if u == "ml":
        return t("voice.unit_ml", lang)
    return unit


def _spoken_window_str(sched: Any, lang: str) -> str:
    if sched is None or not getattr(sched, "windows", None):
        return t("voice.window_check_weather", lang)
    w = sched.windows[0]
    s_dt = datetime.fromisoformat(w.start_iso).astimezone(IST)
    e_dt = datetime.fromisoformat(w.end_iso).astimezone(IST)
    mon = t(f"pdf.month_{s_dt.month:02d}", lang)
    return t(
        "voice.window_slot",
        lang,
        day=s_dt.day,
        month=mon,
        start=s_dt.strftime("%H:%M"),
        end=e_dt.strftime("%H:%M"),
    )


def _spoken_phi(guidance: dict[str, Any] | None, lang: str) -> str:
    if not guidance:
        return t("voice.phi_packet", lang)
    raw = str(guidance.get("phi_days") or "").strip()
    if not raw or "follow" in raw.lower() or raw.upper() == "N/A":
        return t("voice.phi_packet", lang)
    cleaned = raw.replace("days", "").replace("-", " " + t("voice.to_word", lang) + " ").strip()
    return t("voice.phi_days_spelled", lang, days=cleaned)


def build_spoken_summary(
    result: Any,
    lang: str = "en",
    variant: str = "brief",
) -> dict[str, Any]:
    """Build language-neutral spoken decision summary in fixed 5-part order:
    (a) found, (b) action & why, (c) gated spray OR non-chemical step, (d) safety, (e) disclaimer.
    """
    code = normalize_lang(lang)
    is_full = str(variant).strip().lower() == "full"

    if result is None:
        parts = [
            t("voice.no_scan_yet", code),
            t("voice.safety_general", code),
            t("voice.closing_disclaimer", code),
        ]
        txt = " ".join(parts)
        return {
            "text": txt,
            "word_count": len(txt.split()),
            "variant": "full" if is_full else "brief",
            "lang": code,
            "chemical_spoken": False,
        }

    quality = getattr(result, "quality", None)
    crop_res = getattr(result, "crop_result", None)
    decision = getattr(result, "decision", None)
    preds = list(getattr(result, "top_predictions", []) or [])
    advisory = dict(getattr(result, "advisory", {}) or {})
    weather = getattr(result, "weather", None)
    severity = getattr(result, "severity", None)

    abstained = bool(getattr(decision, "abstained", False)) if decision else True
    action_en = getattr(decision, "action", ACTION_EXPERT) if decision else ACTION_EXPERT
    top_class_id = str(preds[0]["class_name"]) if (preds and not abstained) else None

    # Strictly enforce Global Rule 1 before ANY medicine name or dose is spoken
    chem_allowed = (
        (quality is None or quality.passed)
        and (crop_res is None or crop_res.supported)
        and (not abstained)
        and (action_en == ACTION_INTERVENE)
        and bool(top_class_id)
        and (not str(top_class_id).lower().endswith("___healthy"))
        and bool(advisory.get("chemical_advice_allowed", False))
        and advisory.get("advisory_status") == "VERIFIED_ROW"
    )

    # (a) What was found
    if quality is not None and not quality.passed:
        sec_a = t("voice.found_quality_fail", code)
    elif crop_res is not None and not crop_res.supported:
        if crop_res.name == "unrecognized":
            sec_a = t("voice.found_unrecognized", code)
        else:
            sec_a = t("voice.found_unsupported", code, crop=localize_crop(crop_res.name, code))
    elif abstained or not top_class_id:
        sec_a = t("voice.found_unsure", code)
    elif top_class_id.lower().endswith("___healthy"):
        crop_disp = localize_crop(crop_res.name if crop_res else top_class_id.split("___")[0], code)
        sec_a = t("voice.found_healthy", code, crop=crop_disp)
    else:
        crop_disp = localize_crop(crop_res.name if crop_res else top_class_id.split("___")[0], code)
        dis_disp = _short_spoken_disease(top_class_id, code)
        sec_a = t("voice.found_disease", code, crop=crop_disp, disease=dis_disp)

    # (b) What to do and why
    if quality is not None and not quality.passed:
        sec_b = t("voice.do_retake", code)
    elif crop_res is not None and not crop_res.supported:
        sec_b = t("voice.do_unsupported", code)
    elif abstained:
        sec_b = t("voice.do_expert", code)
    elif action_en == ACTION_INTERVENE:
        sec_b = t("voice.do_intervene", code)
    elif action_en == ACTION_DELAY:
        if weather is not None and getattr(weather, "status", "") == "unknown":
            sec_b = t("voice.do_delay_unknown_wx", code)
        else:
            sec_b = t("voice.do_delay_weather", code)
    elif action_en == ACTION_MONITOR:
        if top_class_id and top_class_id.lower().endswith("___healthy"):
            sec_b = t("voice.do_monitor_healthy", code)
        else:
            sec_b = t("voice.do_monitor_small", code)
    else:
        sec_b = t("voice.do_expert", code)

    # (c) Conditional medicine/quantity OR non-chemical step (never leak chemicals if blocked!)
    sec_c = ""
    guidance = advisory.get("guidance") if isinstance(advisory.get("guidance"), dict) else None
    qty = dict(advisory.get("quantity") or {})
    dtype = str(advisory.get("disease_type", ""))

    if chem_allowed and guidance and qty.get("available"):
        med_type_key = "voice.med_acaricide" if dtype == "mite" else "voice.med_fungicide"
        med_type = t(med_type_key, code)
        ai_short = str(guidance.get("active_ingredient", "")).split("(", 1)[0].strip()
        u_spelled = _spell_unit(str(qty.get("dose_unit") or ""), code)
        dmin = qty.get("dose_min_per_litre")
        dmax = qty.get("dose_max_per_litre")
        dose_txt = f"{dmin}" if dmin == dmax else f"{dmin} {t('voice.to_word', code)} {dmax}"
        tmin = qty.get("tank_product_min")
        tmax = qty.get("tank_product_max")
        tank_txt = f"{tmin}" if tmin == tmax else f"{tmin} {t('voice.to_word', code)} {tmax}"
        tank_l = int(round(float(qty.get("tank_litres", 15.0))))
        sched = getattr(weather, "spray_schedule", None) if weather is not None else None
        win_txt = _spoken_window_str(sched, code)
        sec_c = t(
            "voice.spray_plan",
            code,
            med_type=med_type,
            ai=ai_short,
            dose=dose_txt,
            unit=u_spelled,
            tank_qty=tank_txt,
            tank_l=tank_l,
            window=win_txt,
        )
        if is_full:
            non_chem = t(f"adv_row.{top_class_id}.non_chemical", code)
            sec_c = f"{sec_c} {t('voice.sprays_gap', code)} {non_chem}"
    elif (quality is None or quality.passed) and (crop_res is None or crop_res.supported) and not abstained:
        if dtype == "viral":
            sec_c = t("voice.nonchem_viral", code)
        elif dtype == "bacterial":
            sec_c = t("voice.nonchem_bacterial", code)
        elif advisory.get("advisory_status") == "UNVERIFIED_CONSULT_AGRONOMIST":
            sec_c = t("voice.nonchem_unverified", code)
        elif top_class_id and not top_class_id.lower().endswith("___healthy"):
            if action_en == ACTION_DELAY:
                sched = getattr(weather, "spray_schedule", None) if weather is not None else None
                if sched and getattr(sched, "windows", None):
                    sec_c = _spoken_window_str(sched, code)
                else:
                    sec_c = t("voice.nonchem_clean", code)
            else:
                sec_c = t("voice.nonchem_clean", code)
        if is_full and top_class_id:
            extra = t(f"adv_row.{top_class_id}.non_chemical", code)
            if extra != f"adv_row.{top_class_id}.non_chemical":
                sec_c = f"{sec_c} {extra}".strip()

    if is_full and severity is not None and (quality is None or quality.passed):
        sec_c = f"{sec_c} {t('voice.full_area_note', code, area=f'{severity.affected_area_pct:.1f}')}".strip()

    # (d) Safety line (always present before disclaimer)
    if chem_allowed:
        phi_spelled = _spoken_phi(guidance, code)
        sec_d = t("voice.safety_spray", code, phi=phi_spelled)
    else:
        sec_d = t("voice.safety_general", code)

    # (e) Closing disclaimer
    sec_e = t("voice.closing_disclaimer", code)

    ordered = [s.strip() for s in (sec_a, sec_b, sec_c, sec_d, sec_e) if s and s.strip()]
    script_text = " ".join(ordered)

    # Guarantee brief stays <= BRIEF_MAX_WORDS by trimming verbose optional middle clauses while keeping (d)+(e)
    words = script_text.split()
    if (not is_full) and len(words) > BRIEF_MAX_WORDS and sec_c:
        # Trim sec_c slightly if needed while strictly preserving safety + disclaimer at the end
        max_c_words = max(8, BRIEF_MAX_WORDS - len(" ".join([sec_a, sec_b, sec_d, sec_e]).split()))
        c_words = sec_c.split()
        if len(c_words) > max_c_words:
            sec_c_short = " ".join(c_words[:max_c_words]).rstrip(",;:") + "."
            script_text = " ".join(s.strip() for s in (sec_a, sec_b, sec_c_short, sec_d, sec_e) if s.strip())
            words = script_text.split()

    return {
        "text": script_text,
        "word_count": len(words),
        "variant": "full" if is_full else "brief",
        "lang": code,
        "chemical_spoken": chem_allowed,
        "sections": {
            "found": sec_a,
            "action": sec_b,
            "guidance": sec_c,
            "safety": sec_d,
            "disclaimer": sec_e,
        },
    }
