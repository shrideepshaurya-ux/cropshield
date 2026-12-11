"""Feature flag loader reading configs/features.yaml with env & st.secrets overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CFG = _REPO_ROOT / "configs" / "features.yaml"


def _parse_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _read_secret_value(key: str) -> Any:
    """Safely query Streamlit secrets if present without failing when unconfigured."""
    try:
        import streamlit as st  # type: ignore

        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class FeatureFlags:
    """Boolean flags gating optional Voice, STT, and Chatbot LLM components."""

    VOICE_ENABLED: bool = True
    STT_ENABLED: bool = True
    CHAT_LLM_ENABLED: bool = False


def get_feature_flags(config_path: Path | None = None) -> FeatureFlags:
    """Load feature flags (YAML -> st.secrets -> environment variable overrides)."""
    path = config_path or _DEFAULT_CFG
    raw: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except Exception:
            raw = {}

    def _resolve(name: str, fallback: bool) -> bool:
        val: Any = raw.get(name, fallback)
        sec_val = _read_secret_value(name)
        if sec_val is not None:
            val = sec_val
        env_val = os.environ.get(f"CROPSHIELD_{name}")
        if env_val is None:
            env_val = os.environ.get(name)
        if env_val is not None:
            val = env_val
        return _parse_bool(val, fallback)

    return FeatureFlags(
        VOICE_ENABLED=_resolve("VOICE_ENABLED", True),
        STT_ENABLED=_resolve("STT_ENABLED", True),
        CHAT_LLM_ENABLED=_resolve("CHAT_LLM_ENABLED", False),
    )


def is_feature_enabled(flag_name: str, config_path: Path | None = None) -> bool:
    """Return boolean status for one named feature flag."""
    flags = get_feature_flags(config_path=config_path)
    return bool(getattr(flags, flag_name, False))
