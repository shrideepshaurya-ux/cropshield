"""Step 9 & Part 1 Upgrade: Cited official advisory lookup, strict chemical gating, and arithmetic dose calculator."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

ADVISORY_DISCLAIMER = (
    "Decision support, not a prescription. Use only products registered for this crop and pest. "
    "The product label overrides this advice."
)

DOSE_UNAVAILABLE_MSG = "Dose not available - follow the product label"

MANDATORY_SAFETY_REMINDER_KEYS = [
    "adv.pillar_label",
    "adv.pillar_ppe",
    "adv.pillar_phi",
    "adv.pillar_bees",
    "adv.pillar_rotation",
]

MANDATORY_SAFETY_REMINDERS = [
    "Follow the registered product label and local/national regulations (CIB&RC).",
    "Wear recommended Personal Protective Equipment (PPE) during mixing and spraying.",
    "Strictly observe the Pre-Harvest Interval (PHI) before harvesting produce.",
    "Protect bees and water bodies: avoid spraying during flowering/foraging and keep buffer zones.",
    "Rotate active-ingredient mode-of-action groups (FRAC/IRAC) to prevent resistance.",
]

# English fallback label keys per disease class for structured guidance rendering
_ACRE_PER_HECTARE = 2.47105


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        num = float(s)
        return num if num >= 0.0 else None
    except ValueError:
        return None


def _normalize_row(raw: dict[str, str]) -> dict[str, str]:
    row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
    status = row.get("status") or row.get("advisory_status") or "UNVERIFIED"
    row["status"] = status
    row["advisory_status"] = status
    # Maintain compatibility aliases without duplicating data on disk
    row.setdefault("source_name", row.get("source_title", ""))
    row.setdefault("resistance_rotation_note", row.get("rotation_note", ""))
    row.setdefault("product_type", _product_type_for_row(row))
    ai = row.get("active_ingredient", "")
    grp = row.get("frac_irac_group", "")
    row.setdefault("active_ingredient_group", f"{ai} ({grp})" if grp and grp != "None" else ai)
    return row


def _product_type_for_row(row: dict[str, str]) -> str:
    dtype = row.get("disease_type", "").lower()
    mode = row.get("mode", "")
    if dtype == "healthy":
        return "None (healthy foliage)"
    if dtype == "viral":
        return "No chemical cure (roguing & vector control only)"
    if dtype == "bacterial":
        return "Copper-based bactericide group (fungicides alone do not control bacteria)"
    if dtype == "mite":
        return "Registered acaricide / miticide (never apply fungicide)"
    return f"Registered fungicide ({mode})" if mode and mode != "none" else "Consult agronomist / KVK"


def load_advisory_table(csv_path: Path) -> dict[str, dict[str, str]]:
    """Load cited crop-disease advisory rows keyed by PlantVillage class name."""
    rows: dict[str, dict[str, str]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            disease_key = (raw_row.get("disease") or "").strip()
            if disease_key:
                rows[disease_key] = _normalize_row(raw_row)
    return rows


def calculate_spray_quantity(
    row: dict[str, Any] | None,
    tank_litres: float = 15.0,
    area_value: float | None = None,
    area_unit: str = "acre",
) -> dict[str, Any]:
    """Compute spray mix quantities purely by arithmetic from a VERIFIED_ROW.

    Never invents doses. If status != 'VERIFIED_ROW' or dose is missing,
    returns available=False and 'Dose not available - follow the product label'.
    """
    if tank_litres <= 0:
        raise ValueError("Tank size in litres must be positive.")

    if not row or row.get("status") != "VERIFIED_ROW":
        return {
            "available": False,
            "reason": "unverified_or_missing_row",
            "message_key": "adv.dose_unavailable",
            "message": DOSE_UNAVAILABLE_MSG,
            "tank_litres": float(tank_litres),
        }

    d_min = _parse_float(row.get("dose_min_per_litre"))
    d_max = _parse_float(row.get("dose_max_per_litre"))
    d_unit = (row.get("dose_unit") or "").strip()
    if d_min is None or d_max is None or d_min <= 0 or not d_unit:
        return {
            "available": False,
            "reason": "missing_dose",
            "message_key": "adv.dose_unavailable",
            "message": DOSE_UNAVAILABLE_MSG,
            "tank_litres": float(tank_litres),
        }

    tank_min = round(d_min * float(tank_litres), 3)
    tank_max = round(d_max * float(tank_litres), 3)

    out: dict[str, Any] = {
        "available": True,
        "dose_min_per_litre": d_min,
        "dose_max_per_litre": d_max,
        "dose_unit": d_unit,
        "dose_basis": row.get("dose_basis") or "per litre water",
        "tank_litres": float(tank_litres),
        "tank_product_min": tank_min,
        "tank_product_max": tank_max,
        "area_calculated": False,
        "disclaimer": ADVISORY_DISCLAIMER,
    }

    if area_value is not None and float(area_value) > 0:
        a_val = float(area_value)
        unit_norm = (area_unit or "acre").strip().lower()
        area_acres = a_val * _ACRE_PER_HECTARE if unit_norm in ("ha", "hectare", "hectares") else a_val
        v_min = _parse_float(row.get("spray_volume_l_per_acre_min"))
        v_max = _parse_float(row.get("spray_volume_l_per_acre_max"))
        if v_min is not None and v_max is not None and v_min > 0:
            water_min = round(v_min * area_acres, 1)
            water_max = round(v_max * area_acres, 1)
            out.update({
                "area_calculated": True,
                "area_value": a_val,
                "area_unit": "hectare" if unit_norm in ("ha", "hectare", "hectares") else "acre",
                "spray_volume_l_min": water_min,
                "spray_volume_l_max": water_max,
                "area_product_min": round(d_min * water_min, 2),
                "area_product_max": round(d_max * water_max, 2),
            })

    return out


def lookup_advisory(
    predicted_class: str | None,
    abstained: bool,
    csv_path: Path,
    quality_passed: bool = True,
    crop_supported: bool = True,
    action: str | None = None,
    tank_litres: float = 15.0,
    area_value: float | None = None,
    area_unit: str = "acre",
) -> dict[str, Any]:
    """Retrieve official guidance row; releases chemical doses ONLY under strict intervention rules.

    Chemical advice and quantities are displayed ONLY when:
    - quality_passed AND crop_supported AND (not abstained)
    - AND disease_type != 'healthy' AND disease_type != 'viral'
    - AND status == 'VERIFIED_ROW' AND dose exists
    - AND (action is None or action == 'Consider intervention')
    Otherwise returns non-chemical steps and a language-neutral reason key.
    """
    if abstained or not quality_passed or not crop_supported or not predicted_class:
        return {
            "advisory_status": "WITHHELD_ABSTAINED",
            "predicted_class": predicted_class,
            "disease_type": "unknown",
            "chemical_advice_allowed": False,
            "message_key": "adv.msg_withheld",
            "message_params": {},
            "message": "No pesticide guidance released because quality, crop gate, or reliability checks did not pass.",
            "guidance": None,
            "quantity": {"available": False, "message_key": "adv.dose_unavailable", "message": DOSE_UNAVAILABLE_MSG},
            "mandatory_safety_reminder_keys": MANDATORY_SAFETY_REMINDER_KEYS,
            "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
            "disclaimer_key": "legal.disclaimer",
            "disclaimer": ADVISORY_DISCLAIMER,
        }

    table = load_advisory_table(csv_path)
    row = table.get(predicted_class)
    if row is None or row.get("status") == "UNVERIFIED":
        guidance = row or {
            "crop": predicted_class.split("___")[0] if "___" in predicted_class else "",
            "disease": predicted_class,
            "disease_type": "bacterial" if "Bacterial" in predicted_class else ("viral" if "virus" in predicted_class.lower() else "fungal"),
            "product_type": "Consult an agronomist (no verified rate in official table)",
            "active_ingredient": "Not listed — consult an agronomist / KVK",
            "active_ingredient_group": "Not listed — consult an agronomist",
            "frac_irac_group": "Unverified",
            "non_chemical_options": "Isolate severely affected leaves, improve field sanitation, and seek local KVK advice.",
            "vector_management": "N/A",
            "phi_days": "Follow official product label",
            "ppe_summary": "Follow official product label",
            "bee_water_safety": "Avoid drift near bees and water bodies",
            "rotation_note": "Follow official extension guidance",
            "resistance_rotation_note": "Follow official extension guidance",
            "source_title": row.get("source_title", "Unverified disease fallback") if row else "Unverified disease fallback",
            "source_name": row.get("source_title", "Unverified disease fallback") if row else "Unverified disease fallback",
            "source_url": row.get("source_url", "") if row else "",
            "registration_check_url": row.get("registration_check_url", "") if row else "",
            "last_verified_date": row.get("last_verified_date", "") if row else "",
            "status": "UNVERIFIED",
        }
        return {
            "advisory_status": "UNVERIFIED_CONSULT_AGRONOMIST",
            "predicted_class": predicted_class,
            "disease_type": guidance.get("disease_type", "unknown"),
            "chemical_advice_allowed": False,
            "message_key": "adv.msg_unverified",
            "message_params": {"disease": predicted_class},
            "message": (
                f"No verified dose row exists in the official table for '{predicted_class}'. "
                "Consult an agronomist or local Krishi Vigyan Kendra (KVK)."
            ),
            "guidance": guidance,
            "quantity": {"available": False, "message_key": "adv.dose_unavailable", "message": DOSE_UNAVAILABLE_MSG},
            "mandatory_safety_reminder_keys": MANDATORY_SAFETY_REMINDER_KEYS,
            "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
            "disclaimer_key": "legal.disclaimer",
            "disclaimer": ADVISORY_DISCLAIMER,
        }

    dtype = row.get("disease_type", "fungal").lower()
    if row["status"] == "NO_TREATMENT_NEEDED" or dtype == "healthy":
        return {
            "advisory_status": "NO_TREATMENT_NEEDED",
            "predicted_class": predicted_class,
            "disease_type": "healthy",
            "chemical_advice_allowed": False,
            "message_key": "adv.msg_healthy",
            "message_params": {},
            "message": "Healthy foliage predicted; no chemical intervention indicated.",
            "guidance": row,
            "quantity": {"available": False, "message_key": "adv.dose_unavailable", "message": DOSE_UNAVAILABLE_MSG},
            "mandatory_safety_reminder_keys": MANDATORY_SAFETY_REMINDER_KEYS,
            "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
            "disclaimer_key": "legal.disclaimer",
            "disclaimer": ADVISORY_DISCLAIMER,
        }

    if dtype == "viral":
        return {
            "advisory_status": row["status"],
            "predicted_class": predicted_class,
            "disease_type": "viral",
            "chemical_advice_allowed": False,
            "message_key": "adv.msg_viral_no_cure",
            "message_params": {"disease": predicted_class},
            "message": "No chemical cure exists for viral infection; remove infected plants immediately and follow vector management.",
            "guidance": row,
            "quantity": {"available": False, "message_key": "adv.dose_unavailable", "message": DOSE_UNAVAILABLE_MSG},
            "mandatory_safety_reminder_keys": MANDATORY_SAFETY_REMINDER_KEYS,
            "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
            "disclaimer_key": "legal.disclaimer",
            "disclaimer": ADVISORY_DISCLAIMER,
        }

    # Fungal or mite disease with VERIFIED_ROW
    action_permits_chem = (action is None) or (action == "Consider intervention")
    qty = calculate_spray_quantity(row, tank_litres=tank_litres, area_value=area_value, area_unit=area_unit)
    chem_allowed = action_permits_chem and bool(qty.get("available"))

    if not action_permits_chem:
        msg_key = "adv.msg_withheld_non_intervene"
        msg_txt = f"Non-chemical preventive guidance only (current action: '{action}'; no chemical spray advised)."
        qty_shown: dict[str, Any] = {
            "available": False,
            "reason": f"action_is_{action}",
            "message_key": "adv.dose_withheld_action",
            "message": "No spray needed or delayed right now; chemical quantity withheld.",
        }
    else:
        msg_key = "adv.msg_verified"
        msg_txt = f"Official extension reference retrieved for {predicted_class}."
        qty_shown = qty

    return {
        "advisory_status": row["status"],
        "predicted_class": predicted_class,
        "disease_type": dtype,
        "chemical_advice_allowed": chem_allowed,
        "message_key": msg_key,
        "message_params": {"disease": predicted_class, "action": action or ""},
        "message": msg_txt,
        "guidance": row,
        "quantity": qty_shown,
        "mandatory_safety_reminder_keys": MANDATORY_SAFETY_REMINDER_KEYS,
        "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
        "disclaimer_key": "legal.disclaimer",
        "disclaimer": ADVISORY_DISCLAIMER,
    }


def compute_label_dose_mix(
    label_rate_per_liter: float | None = None,
    tank_volume_liters: float | None = None,
    label_rate_per_hectare: float | None = None,
    treated_area_hectares: float | None = None,
    unit_label: str = "g or mL",
) -> dict[str, Any]:
    """Pure arithmetic helper operating ONLY on farmer-entered product label rates."""
    result: dict[str, Any] = {
        "unit_label": unit_label,
        "disclaimer": "Arithmetic based strictly on the label rate entered by the farmer.",
    }

    if label_rate_per_liter is not None and tank_volume_liters is not None:
        if label_rate_per_liter <= 0 or tank_volume_liters <= 0:
            raise ValueError("Label rate per liter and tank volume must be positive.")
        result["tank_total_product"] = round(float(label_rate_per_liter) * float(tank_volume_liters), 3)
        result["tank_volume_liters"] = float(tank_volume_liters)

    if label_rate_per_hectare is not None and treated_area_hectares is not None:
        if label_rate_per_hectare <= 0 or treated_area_hectares <= 0:
            raise ValueError("Label rate per hectare and treated area must be positive.")
        result["area_total_product"] = round(float(label_rate_per_hectare) * float(treated_area_hectares), 3)
        result["treated_area_hectares"] = float(treated_area_hectares)

    if "tank_total_product" not in result and "area_total_product" not in result:
        raise ValueError(
            "Provide either (label_rate_per_liter and tank_volume_liters) or "
            "(label_rate_per_hectare and treated_area_hectares)."
        )

    return result
