"""Step 8 & Part 2: Open-Meteo 48h IST weather fetcher, manual fallback, and cited spray timing rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any

import requests
import yaml

from src.weather.spray_window import SprayScheduleResult, find_spray_windows


@dataclass
class WeatherContext:
    """Normalized meteorological context with language-neutral reason keys."""

    source: str  # "open-meteo", "manual", or "unknown"
    status: str  # "favorable", "unfavorable", or "unknown"
    temperature_c: float | None = None
    relative_humidity_pct: float | None = None
    wind_speed_kmh: float | None = None
    current_rain_mm: float | None = None
    forecast_max_rain_prob_pct: float | None = None
    forecast_total_rain_mm: float | None = None
    lookahead_hours: int = 4
    delay_recommended: bool = False
    reasons: list[str] = field(default_factory=list)
    reason_keys: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, str]] = field(default_factory=list)
    spray_schedule: SprayScheduleResult | None = None
    error: str | None = None


def load_weather_rules(config_path: Path) -> dict[str, Any]:
    """Load cited weather rules YAML."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or "rules" not in data:
        raise ValueError(f"Invalid weather rules YAML at {config_path}")
    return data


def _number(value: Any, lower: float, upper: float = float("inf")) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) and lower <= number <= upper else None


def _rain_lookahead(current_time: Any, hourly: dict, hours: int) -> tuple[list[float], list[float]]:
    """Use consecutive future forecast timestamps with valid precipitation readings."""
    times, probabilities, amounts = (hourly.get(k) for k in ("time", "precipitation_probability", "rain"))
    if not all(isinstance(series, list) for series in (times, probabilities, amounts)):
        return [], []
    if not len(times) == len(probabilities) == len(amounts):
        return [], []
    try:
        now = datetime.fromisoformat(current_time)
        stamps = [datetime.fromisoformat(stamp) for stamp in times]
    except (TypeError, ValueError):
        return [], []
    by_time = dict(zip(stamps, zip(probabilities, amounts)))
    if len(stamps) != len(by_time):
        return [], []
    first = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    slots = hours + int(now != now.replace(minute=0, second=0, microsecond=0))
    selected = [by_time.get(first + timedelta(hours=i)) for i in range(slots)]
    if any(pair is None for pair in selected):
        return [], []
    parsed = [(_number(prob, 0, 100), _number(rain, 0)) for prob, rain in selected]
    if any(prob is None or rain is None for prob, rain in parsed):
        return [], []
    return [prob for prob, _ in parsed], [rain for _, rain in parsed]


def fetch_open_meteo_weather(
    latitude: float,
    longitude: float,
    config_path: Path,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Fetch current + 48-hour IST hourly forecast from Open-Meteo; never fabricates data."""
    cfg = load_weather_rules(config_path)
    provider = cfg.get("provider", {})
    endpoint = provider["endpoint"]
    timeout = int(timeout_seconds or provider.get("timeout_seconds", 10))
    lookahead = int(cfg["rules"]["rainfastness_forecast"].get("lookahead_hours", 4))
    horizon = int(provider.get("forecast_hours", 48))
    tz = str(provider.get("timezone", "Asia/Kolkata"))

    params = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,rain",
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation_probability,rain",
        "forecast_hours": max(horizon, lookahead, 6),
        "timezone": tz,
    }
    try:
        resp = requests.get(endpoint, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        return {
            "source": "unknown",
            "error": f"Open-Meteo request failed: {type(exc).__name__}: {exc}",
        }

    if not isinstance(payload, dict):
        return {"source": "unknown", "error": "Weather response is incomplete."}
    current = payload.get("current")
    hourly = payload.get("hourly")
    if not isinstance(current, dict) or not isinstance(hourly, dict):
        return {"source": "unknown", "error": "Weather response is incomplete."}
    next_probs, next_rains = _rain_lookahead(current.get("time"), hourly, lookahead)
    complete = len(next_probs) == len(next_rains) and len(next_probs) >= lookahead

    return {
        "source": "open-meteo",
        "latitude": float(latitude),
        "longitude": float(longitude),
        "timezone": tz,
        "temperature_c": _number(current.get("temperature_2m"), -90, 65),
        "relative_humidity_pct": _number(current.get("relative_humidity_2m"), 0, 100),
        "wind_speed_kmh": _number(current.get("wind_speed_10m"), 0),
        "current_rain_mm": _number(current.get("rain"), 0),
        "forecast_max_rain_prob_pct": max(next_probs) if complete else None,
        "forecast_total_rain_mm": sum(next_rains) if complete else None,
        "lookahead_hours": lookahead,
        "hourly": hourly if hourly.get("time") else None,
    }


def evaluate_weather_rules(
    weather_data: dict[str, Any] | None,
    config_path: Path,
) -> WeatherContext:
    """Evaluate spray timing rules & 48h IST schedule; missing data returns 'unknown'."""
    cfg = load_weather_rules(config_path)
    rules = cfg["rules"]
    source_map = {s["id"]: s for s in cfg.get("sources", [])}
    lookahead = int(rules["rainfastness_forecast"].get("lookahead_hours", 4))

    if not weather_data:
        sched = find_spray_windows(None, config_path=config_path, weather_source="unknown")
        return WeatherContext(
            source="unknown",
            status="unknown",
            lookahead_hours=lookahead,
            delay_recommended=True,
            reasons=["Weather data unavailable ('unknown'): verify wind, temperature, and rain before spraying."],
            reason_keys=[{"key": "wx.reason_unavailable", "params": {}}],
            spray_schedule=sched,
        )

    temp = _number(weather_data.get("temperature_c"), -90, 65)
    rh = _number(weather_data.get("relative_humidity_pct"), 0, 100)
    wind = _number(weather_data.get("wind_speed_kmh"), 0)
    cur_rain = _number(weather_data.get("current_rain_mm"), 0)
    fc_prob = _number(weather_data.get("forecast_max_rain_prob_pct"), 0, 100)
    fc_rain = _number(weather_data.get("forecast_total_rain_mm"), 0)
    source = str(weather_data.get("source") or "manual")
    hourly = weather_data.get("hourly")

    if all(v is None for v in (temp, rh, wind, cur_rain, fc_prob, fc_rain)) and not hourly:
        sched = find_spray_windows(None, config_path=config_path, weather_source="unknown")
        return WeatherContext(
            source="unknown",
            status="unknown",
            lookahead_hours=lookahead,
            delay_recommended=True,
            reasons=["Weather fields are missing ('unknown'): verify local weather manually."],
            reason_keys=[{"key": "wx.reason_missing_fields", "params": {}}],
            spray_schedule=sched,
            error=weather_data.get("error"),
        )

    reasons: list[str] = []
    reason_keys: list[dict[str, Any]] = []
    citations_used: dict[str, dict[str, str]] = {}

    def _cite(rule_key: str) -> None:
        sid = rules[rule_key]["source_id"]
        if sid in source_map:
            citations_used[sid] = source_map[sid]

    # 1. Rain / forecast rainfastness check
    rain_cfg = rules["rainfastness_forecast"]
    if cur_rain is not None and float(cur_rain) >= float(rain_cfg["current_rain_mm_delay_threshold"]):
        reasons.append(f"Active rain ({float(cur_rain):.2f} mm) — wash-off risk.")
        reason_keys.append({"key": "wx.reason_active_rain", "params": {"rain": f"{float(cur_rain):.2f}"}})
        _cite("rainfastness_forecast")
    if fc_prob is not None and float(fc_prob) >= float(rain_cfg["rain_prob_delay_pct"]):
        reasons.append(
            f"Rain probability {float(fc_prob):.0f}% within next {lookahead}h — insufficient rainfast drying window."
        )
        reason_keys.append(
            {"key": "wx.reason_rain_prob", "params": {"prob": f"{float(fc_prob):.0f}", "hours": lookahead}}
        )
        _cite("rainfastness_forecast")
    if fc_rain is not None and float(fc_rain) >= float(rain_cfg["rain_mm_delay_threshold"]):
        reasons.append(f"Forecast rain {float(fc_rain):.2f} mm within next {lookahead}h — delay spraying.")
        reason_keys.append(
            {"key": "wx.reason_fc_rain", "params": {"rain": f"{float(fc_rain):.2f}", "hours": lookahead}}
        )
        _cite("rainfastness_forecast")

    # 2. Wind drift & calm inversion check
    wind_cfg = rules["wind_speed_kmh"]
    if wind is not None:
        w = float(wind)
        if w > float(wind_cfg["max_safe_ground_spray"]):
            reasons.append(
                f"High wind speed ({w:.1f} km/h > {wind_cfg['max_safe_ground_spray']} km/h) — off-target spray drift risk."
            )
            reason_keys.append(
                {"key": "wx.reason_high_wind", "params": {"wind": f"{w:.1f}", "limit": wind_cfg["max_safe_ground_spray"]}}
            )
            _cite("wind_speed_kmh")
        elif w < float(wind_cfg["inversion_calm_threshold"]):
            reasons.append(
                f"Dead-calm wind ({w:.1f} km/h < {wind_cfg['inversion_calm_threshold']} km/h) — temperature-inversion drift risk."
            )
            reason_keys.append(
                {
                    "key": "wx.reason_calm_wind",
                    "params": {"wind": f"{w:.1f}", "limit": wind_cfg["inversion_calm_threshold"]},
                }
            )
            _cite("wind_speed_kmh")

    # 3. Temperature check
    temp_cfg = rules["temperature_c"]
    if temp is not None:
        t = float(temp)
        if t > float(temp_cfg["max_safe_c"]):
            reasons.append(
                f"High temperature ({t:.1f} C > {temp_cfg['max_safe_c']} C) — droplet evaporation and leaf scorch risk."
            )
            reason_keys.append({"key": "wx.reason_high_temp", "params": {"temp": f"{t:.1f}", "limit": temp_cfg["max_safe_c"]}})
            _cite("temperature_c")
        elif t < float(temp_cfg["min_c"]):
            reasons.append(f"Low temperature ({t:.1f} C < {temp_cfg['min_c']} C) — reduced plant uptake/efficacy.")
            reason_keys.append({"key": "wx.reason_low_temp", "params": {"temp": f"{t:.1f}", "limit": temp_cfg["min_c"]}})
            _cite("temperature_c")

    # 4. Relative humidity check
    rh_cfg = rules["relative_humidity_pct"]
    if rh is not None:
        h = float(rh)
        if h < float(rh_cfg["min_safe_pct"]):
            reasons.append(f"Low relative humidity ({h:.0f}% < {rh_cfg['min_safe_pct']}%) — rapid droplet evaporation hazard.")
            reason_keys.append({"key": "wx.reason_low_rh", "params": {"rh": f"{h:.0f}", "limit": rh_cfg["min_safe_pct"]}})
            _cite("relative_humidity_pct")
        elif h > float(rh_cfg["max_dew_runoff_pct"]):
            reasons.append(f"Excessive humidity/dew ({h:.0f}% > {rh_cfg['max_dew_runoff_pct']}%) — leaf runoff risk.")
            reason_keys.append({"key": "wx.reason_high_rh", "params": {"rh": f"{h:.0f}", "limit": rh_cfg["max_dew_runoff_pct"]}})
            _cite("relative_humidity_pct")

    missing_critical = any(v is None for v in (wind, temp, rh, cur_rain, fc_prob, fc_rain))
    if missing_critical:
        reasons.append("Partial weather data missing ('unknown' field present); confirm conditions on-site.")
        reason_keys.append({"key": "wx.reason_partial_missing", "params": {}})

    if reasons:
        status = "unknown" if missing_critical and len(reasons) == 1 else "unfavorable"
        delay = True
    else:
        status = "favorable"
        delay = False
        reasons.append(
            f"Weather favorable for ground spraying (wind {wind:.1f} km/h, temp {temp:.1f} C, RH {rh:.0f}%, low {lookahead}h rain risk)."
        )
        reason_keys.append(
            {
                "key": "wx.reason_favorable",
                "params": {"wind": f"{wind:.1f}", "temp": f"{temp:.1f}", "rh": f"{rh:.0f}", "hours": lookahead},
            }
        )
        _cite("wind_speed_kmh")
        _cite("rainfastness_forecast")

    spray_schedule = find_spray_windows(hourly, config_path=config_path, weather_source=source)

    return WeatherContext(
        source=source,
        status=status,
        temperature_c=temp,
        relative_humidity_pct=rh,
        wind_speed_kmh=wind,
        current_rain_mm=cur_rain,
        forecast_max_rain_prob_pct=fc_prob,
        forecast_total_rain_mm=fc_rain,
        lookahead_hours=lookahead,
        delay_recommended=delay,
        reasons=reasons,
        reason_keys=reason_keys,
        citations=list(citations_used.values()),
        spray_schedule=spray_schedule,
        error=weather_data.get("error"),
    )
