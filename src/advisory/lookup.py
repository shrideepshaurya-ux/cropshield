"""Step 9: Official-source advisory CSV lookup and farmer-entered dose arithmetic helper."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

ADVISORY_DISCLAIMER = (
    "Notice: This advisory table is retrieved from cited extension sources for prototype "
    "decision support only and CANNOT be validated for agronomic correctness. "
    "It is NOT a pesticide prescription."
)

MANDATORY_SAFETY_REMINDERS = [
    "Follow the registered product label and local/national regulations (CIB&RC).",
    "Wear recommended Personal Protective Equipment (PPE) during mixing and spraying.",
    "Strictly observe the Pre-Harvest Interval (PHI) before harvesting fruit.",
    "Protect bees and water bodies: avoid spraying during flowering/foraging and keep buffer zones.",
    "Rotate active-ingredient mode-of-action groups (FRAC/IRAC) to prevent resistance.",
]


def load_advisory_table(csv_path: Path) -> dict[str, dict[str, str]]:
    """Load verified crop-disease advisory rows keyed by PlantVillage class name."""
    rows: dict[str, dict[str, str]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            disease_key = (row.get("disease") or "").strip()
            if disease_key:
                rows[disease_key] = dict(row)
    return rows


def lookup_advisory(
    predicted_class: str | None,
    abstained: bool,
    csv_path: Path,
) -> dict[str, Any]:
    """Retrieve official guidance row; never generates pesticide names or doses.

    If abstained -> releases ZERO pesticide guidance.
    If disease lacks a verified row -> returns 'Consult an agronomist'.
    """
    if abstained or not predicted_class:
        return {
            "advisory_status": "WITHHELD_ABSTAINED",
            "predicted_class": predicted_class,
            "message": "No pesticide guidance released because quality or reliability checks did not pass.",
            "guidance": None,
            "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
            "disclaimer": ADVISORY_DISCLAIMER,
        }

    table = load_advisory_table(csv_path)
    row = table.get(predicted_class)
    if row is None:
        return {
            "advisory_status": "UNVERIFIED_CONSULT_AGRONOMIST",
            "predicted_class": predicted_class,
            "message": (
                f"No verified official advisory row exists in the table for '{predicted_class}'. "
                "Consult an agronomist or local Krishi Vigyan Kendra (KVK)."
            ),
            "guidance": {
                "product_type": "Consult an agronomist (no row in verified table)",
                "active_ingredient_group": "Not listed — consult an agronomist",
                "non_chemical_options": "Isolate severely affected leaves and seek local extension advice.",
                "phi_days": "Follow official product label",
                "ppe_summary": "Follow official product label",
                "bee_water_safety": "Avoid drift near bees and water bodies",
                "resistance_rotation_note": "Follow official extension guidance",
                "source_name": "Unverified disease fallback",
                "source_url": "",
                "source_date": "",
            },
            "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
            "disclaimer": ADVISORY_DISCLAIMER,
        }

    return {
        "advisory_status": row["advisory_status"],
        "predicted_class": predicted_class,
        "message": (
            "Healthy foliage predicted; no chemical intervention indicated."
            if row["advisory_status"] == "NO_TREATMENT_NEEDED"
            else f"Official extension reference retrieved for {predicted_class}."
        ),
        "guidance": row,
        "mandatory_safety_reminders": MANDATORY_SAFETY_REMINDERS,
        "disclaimer": ADVISORY_DISCLAIMER,
    }


def compute_label_dose_mix(
    label_rate_per_liter: float | None = None,
    tank_volume_liters: float | None = None,
    label_rate_per_hectare: float | None = None,
    treated_area_hectares: float | None = None,
    unit_label: str = "g or mL",
) -> dict[str, Any]:
    """Pure arithmetic helper operating ONLY on farmer-entered product label rates.

    Never recommends, stores, or guesses a pesticide dose.
    """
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
