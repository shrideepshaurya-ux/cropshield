"""Centralized i18n translation catalog package for CropShield (en / hi / mr)."""

from src.i18n.catalog import (
    DEFAULT_LANG,
    SUPPORTED_LANGS,
    format_ist_datetime,
    localize_action,
    localize_class,
    localize_crop,
    localize_reason_keys,
    normalize_lang,
    t,
)

__all__ = [
    "DEFAULT_LANG",
    "SUPPORTED_LANGS",
    "format_ist_datetime",
    "localize_action",
    "localize_class",
    "localize_crop",
    "localize_reason_keys",
    "normalize_lang",
    "t",
]
