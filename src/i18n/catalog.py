"""Centralized i18n catalog loader with placeholder formatting and English fallback logging."""

from __future__ import annotations

import functools
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SUPPORTED_LANGS: tuple[str, ...] = ("en", "hi")
DEFAULT_LANG: str = "en"
IST = timezone(timedelta(hours=5, minutes=30), name="IST")

_LOGGER = logging.getLogger("cropshield.i18n")
_WARNED_MISSING: set[tuple[str, str]] = set()
_REPO_ROOT = Path(__file__).resolve().parents[2]
_I18N_DIR = _REPO_ROOT / "i18n"

_ACTION_KEY_BY_EN: dict[str, str] = {
    "No spray / monitor": "act.no_spray_monitor",
    "Consider intervention": "act.consider_intervention",
    "Delay and reassess": "act.delay_reassess",
    "Expert verification": "act.expert_verification",
}


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def normalize_lang(lang: str | None) -> str:
    """Normalize language code ('en'/'hi'); defaults safely to 'en'."""
    if not lang:
        return DEFAULT_LANG
    code = str(lang).strip().lower()
    if code in SUPPORTED_LANGS:
        return code
    return DEFAULT_LANG


@functools.lru_cache(maxsize=8)
def load_catalog(lang: str) -> dict[str, str]:
    """Load flat JSON translation catalog for a normalized language code."""
    code = normalize_lang(lang)
    path = _I18N_DIR / f"{code}.json"
    if not path.is_file():
        path = _I18N_DIR / f"{DEFAULT_LANG}.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()}


def t(key: str, lang: str | None = None, **vars: Any) -> str:
    """Translate flat key with placeholders; logs missing non-English keys and falls back to English."""
    target = normalize_lang(lang)
    catalog = load_catalog(target)
    template = catalog.get(key)

    if template is None:
        if target != DEFAULT_LANG:
            pair = (target, key)
            if pair not in _WARNED_MISSING:
                _WARNED_MISSING.add(pair)
                _LOGGER.warning("Missing translation key %r for lang=%r; falling back to 'en'.", key, target)
        en_cat = load_catalog(DEFAULT_LANG)
        template = en_cat.get(key)
        if template is None:
            pair_en = (DEFAULT_LANG, key)
            if pair_en not in _WARNED_MISSING:
                _WARNED_MISSING.add(pair_en)
                _LOGGER.warning("Unknown translation key %r not found in 'en.json'.", key)
            return key

    if vars:
        return template.format_map(_SafeFormatDict(vars))
    return template


def localize_class(class_id: str | None, lang: str | None = None) -> str:
    """Translate canonical PlantVillage class ID keeping technical ID intact where needed."""
    if not class_id:
        return t("common.na", lang)
    key = f"cls.{class_id}"
    val = t(key, lang)
    return val if val != key else class_id


def localize_crop(crop_name: str | None, lang: str | None = None) -> str:
    """Translate crop-gate class name safely."""
    if not crop_name:
        return t("common.unknown", lang)
    norm = str(crop_name).strip().lower()
    key = f"crop_name.{norm}"
    val = t(key, lang)
    return val if val != key else crop_name


def localize_action(action: str | None, lang: str | None = None, action_key: str | None = None) -> str:
    """Translate one of the four decision actions cleanly."""
    if action_key:
        return t(action_key, lang)
    if action and action in _ACTION_KEY_BY_EN:
        return t(_ACTION_KEY_BY_EN[action], lang)
    return action or t("common.na", lang)


def localize_reason_keys(
    reason_keys: list[dict[str, Any]] | None,
    fallback_reasons: list[str] | None,
    lang: str | None = None,
) -> list[str]:
    """Render structured {key, params} items dynamically into the chosen language."""
    if not reason_keys:
        return list(fallback_reasons or [])
    out: list[str] = []
    for item in reason_keys:
        if not isinstance(item, dict) or "key" not in item:
            continue
        k = str(item["key"])
        params = dict(item.get("params") or {})
        # Localize embedded crop/action params when present
        if "crop" in params:
            params["crop"] = localize_crop(str(params["crop"]), lang)
        if "action" in params:
            params["action"] = localize_action(str(params["action"]), lang)
        if "class_id" in params:
            params["class_id"] = localize_class(str(params["class_id"]), lang)
        out.append(t(k, lang, **params))
    return out


def format_ist_datetime(dt: datetime | None = None, lang: str | None = None) -> str:
    """Format timestamp in IST using localized month name and readable HH:MM IST."""
    cur = dt.astimezone(IST) if dt else datetime.now(IST)
    mon_key = f"pdf.month_{cur.month:02d}"
    mon_name = t(mon_key, lang)
    return f"{cur.day:02d} {mon_name} {cur.year}, {cur.strftime('%H:%M')} IST"


def format_ist_window(start_iso: str, end_iso: str, lang: str | None = None) -> str:
    """Format an ISO start-end interval in local IST with localized month."""
    s_dt = datetime.fromisoformat(start_iso).astimezone(IST)
    e_dt = datetime.fromisoformat(end_iso).astimezone(IST)
    mon_name = t(f"pdf.month_{s_dt.month:02d}", lang)
    return f"{s_dt.day:02d} {mon_name} {s_dt.strftime('%H:%M')} - {e_dt.strftime('%H:%M')} IST"


def localize_schedule_summary(sched: Any, lang: str | None = None) -> str:
    """Translate a SprayScheduleResult summary dynamically using localized IST month names."""
    if sched is None:
        return t("wx.win_unavailable", lang)
    params = dict(getattr(sched, "summary_params", None) or {})
    reassess_iso = getattr(sched, "reassess_at_iso", None)
    if getattr(sched, "status", "") == "no_window" and reassess_iso:
        params["reassess_time"] = format_ist_datetime(datetime.fromisoformat(reassess_iso), lang)
    windows = getattr(sched, "windows", None) or []
    if getattr(sched, "status", "") == "windows_found" and windows:
        s_dt = datetime.fromisoformat(windows[0].start_iso).astimezone(IST)
        e_dt = datetime.fromisoformat(windows[0].end_iso).astimezone(IST)
        mon_name = t(f"pdf.month_{s_dt.month:02d}", lang)
        params["first_start"] = f"{s_dt.day:02d} {mon_name} {s_dt.strftime('%H:%M')}"
        params["first_end"] = f"{e_dt.strftime('%H:%M')} IST"
    return t(str(getattr(sched, "summary_key", "wx.win_unavailable")), lang, **params)
