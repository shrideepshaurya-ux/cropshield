"""Part 2: 48-hour IST spray-window scheduler using hourly forecast and cited weather rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


@dataclass
class SprayWindow:
    """Single contiguous suitable spray interval in local IST time."""

    start_iso: str
    end_iso: str
    duration_hours: int
    period_key: str  # "wx.period_morning" | "wx.period_evening"
    avg_wind_kmh: float
    avg_temp_c: float
    avg_humidity_pct: float
    max_rain_prob_pct: float
    score: float
    reason_keys: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SprayScheduleResult:
    """Language-neutral spray scheduling recommendation over the next 48 hours (IST)."""

    status: str  # "windows_found" | "no_window" | "unavailable" | "manual_only"
    windows: list[SprayWindow] = field(default_factory=list)
    reassess_at_iso: str | None = None
    summary_key: str = "wx.win_unavailable"
    summary_params: dict[str, Any] = field(default_factory=dict)
    manual_rules_keys: list[str] = field(
        default_factory=lambda: [
            "wx.manual_rule_wind",
            "wx.manual_rule_temp",
            "wx.manual_rule_rh",
            "wx.manual_rule_rain",
            "wx.manual_rule_bees",
        ]
    )


def _load_rules_dict(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _parse_hour_ts(ts_str: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(ts_str))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=IST)
        return dt.astimezone(IST)
    except Exception:
        return None


def find_spray_windows(
    hourly_forecast: dict[str, Any] | None,
    config_path: Path,
    weather_source: str = "unknown",
    now_ist: datetime | None = None,
) -> SprayScheduleResult:
    """Compute the best 1-2 spray windows over the next 48h IST from hourly meteorology.

    Rules enforced per hour:
    - wind in [inversion_calm_threshold, max_safe_ground_spray] (2..12 km/h, ideal 3..7)
    - temperature in [min_c, max_safe_c] (5..30 C)
    - humidity in [min_safe_pct, max_dew_runoff_pct] (50..95%)
    - no current rain (>= 0.1 mm) and no rain within lookahead_hours (4h: prob >= 50% or rain >= 0.5 mm)
    - prefers dawn (05-09 IST) or evening (16-19 IST) and avoids bee-foraging hours (09-16 IST)
    """
    cfg = _load_rules_dict(config_path)
    rules = cfg.get("rules", {})
    wind_cfg = rules["wind_speed_kmh"]
    temp_cfg = rules["temperature_c"]
    rh_cfg = rules["relative_humidity_pct"]
    rain_cfg = rules["rainfastness_forecast"]
    win_cfg = rules.get("spray_window", {})

    horizon = int(win_cfg.get("horizon_hours", 48))
    lookahead = int(rain_cfg.get("lookahead_hours", 4))
    m_start, m_end = win_cfg.get("preferred_morning_hours", [5, 9])
    e_start, e_end = win_cfg.get("preferred_evening_hours", [16, 19])
    b_start, b_end = win_cfg.get("bee_foraging_hours", [9, 16])
    avoid_night = bool(win_cfg.get("avoid_night_hours", True))
    max_windows = int(win_cfg.get("max_windows", 2))

    ref_now = (now_ist.astimezone(IST) if now_ist else datetime.now(IST)).replace(minute=0, second=0, microsecond=0)

    if not hourly_forecast or not hourly_forecast.get("time"):
        if weather_source == "manual":
            return SprayScheduleResult(
                status="manual_only",
                windows=[],
                reassess_at_iso=(ref_now + timedelta(hours=lookahead)).isoformat(),
                summary_key="wx.win_manual_only",
                summary_params={},
            )
        return SprayScheduleResult(
            status="unavailable",
            windows=[],
            reassess_at_iso=(ref_now + timedelta(hours=lookahead)).isoformat(),
            summary_key="wx.win_unavailable",
            summary_params={},
        )

    times = list(hourly_forecast.get("time", []))[:horizon]
    temps = list(hourly_forecast.get("temperature_2m", []))
    rhs = list(hourly_forecast.get("relative_humidity_2m", []))
    winds = list(hourly_forecast.get("wind_speed_10m", []))
    probs = list(hourly_forecast.get("precipitation_probability", []))
    rains = list(hourly_forecast.get("rain", []))

    n = min(len(times), len(temps), len(rhs), len(winds))
    if n == 0:
        return SprayScheduleResult(
            status="unavailable",
            windows=[],
            reassess_at_iso=(ref_now + timedelta(hours=lookahead)).isoformat(),
            summary_key="wx.win_unavailable",
            summary_params={},
        )

    evaluated: list[dict[str, Any]] = []
    for i in range(n):
        dt = _parse_hour_ts(times[i])
        if dt is None:
            continue
        t_v = temps[i]
        h_v = rhs[i]
        w_v = winds[i]
        p_v = probs[i] if i < len(probs) else 0.0
        r_v = rains[i] if i < len(rains) else 0.0
        if any(v is None for v in (t_v, h_v, w_v)):
            evaluated.append({"dt": dt, "ok": False})
            continue

        tf, hf, wf = float(t_v), float(h_v), float(w_v)
        rv = float(r_v) if r_v is not None else 0.0

        # Next `lookahead` hours rainfastness check
        end_idx = min(n, i + lookahead)
        next_probs = [float(probs[j]) for j in range(i, end_idx) if j < len(probs) and probs[j] is not None]
        next_rains = [float(rains[j]) for j in range(i, end_idx) if j < len(rains) and rains[j] is not None]
        max_prob_la = max(next_probs) if next_probs else (float(p_v) if p_v is not None else 0.0)
        tot_rain_la = sum(next_rains) if next_rains else rv

        rain_ok = (
            rv < float(rain_cfg["current_rain_mm_delay_threshold"])
            and max_prob_la < float(rain_cfg["rain_prob_delay_pct"])
            and tot_rain_la < float(rain_cfg["rain_mm_delay_threshold"])
        )
        wind_ok = float(wind_cfg["inversion_calm_threshold"]) <= wf <= float(wind_cfg["max_safe_ground_spray"])
        temp_ok = float(temp_cfg["min_c"]) <= tf <= float(temp_cfg["max_safe_c"])
        rh_ok = float(rh_cfg["min_safe_pct"]) <= hf <= float(rh_cfg["max_dew_runoff_pct"])

        hr = dt.hour
        in_morning = m_start <= hr < m_end
        in_evening = e_start <= hr < e_end
        in_bee = b_start <= hr < b_end
        time_ok = (in_morning or in_evening) if avoid_night else (not in_bee)

        ok = rain_ok and wind_ok and temp_ok and rh_ok and time_ok
        score = 0.0
        if ok:
            score += 2.0 if (in_morning or in_evening) else 0.5
            if float(wind_cfg["ideal_min"]) <= wf <= float(wind_cfg["ideal_max"]):
                score += 1.5
            score += max(0.0, (50.0 - max_prob_la) / 50.0)
            # Slight earliness tiebreaker for prompt treatment
            score -= 0.01 * i

        evaluated.append({
            "dt": dt,
            "ok": ok,
            "score": score,
            "wind": wf,
            "temp": tf,
            "rh": hf,
            "rain_prob": max_prob_la,
            "period_key": "wx.period_morning" if in_morning else "wx.period_evening",
        })

    # Group contiguous suitable hours into SprayWindow blocks (split across morning/evening transitions)
    blocks: list[list[dict[str, Any]]] = []
    cur_block: list[dict[str, Any]] = []
    for item in evaluated:
        if not item.get("ok"):
            if cur_block:
                blocks.append(cur_block)
                cur_block = []
            continue
        if (
            cur_block
            and (item["dt"] - cur_block[-1]["dt"] == timedelta(hours=1))
            and (item["period_key"] == cur_block[-1]["period_key"])
        ):
            cur_block.append(item)
        else:
            if cur_block:
                blocks.append(cur_block)
            cur_block = [item]
    if cur_block:
        blocks.append(cur_block)

    if not blocks:
        last_dt = evaluated[-1]["dt"] if evaluated else ref_now
        reassess = min(last_dt + timedelta(hours=1), ref_now + timedelta(hours=48))
        return SprayScheduleResult(
            status="no_window",
            windows=[],
            reassess_at_iso=reassess.isoformat(),
            summary_key="wx.win_none_48h",
            summary_params={"reassess_time": reassess.strftime("%d %b %H:%M IST")},
        )

    windows: list[SprayWindow] = []
    for blk in blocks:
        start_dt = blk[0]["dt"]
        end_dt = blk[-1]["dt"] + timedelta(hours=1)
        mean_score = sum(x["score"] for x in blk) / len(blk) + min(len(blk), 3) * 0.25
        windows.append(
            SprayWindow(
                start_iso=start_dt.isoformat(),
                end_iso=end_dt.isoformat(),
                duration_hours=len(blk),
                period_key=blk[0]["period_key"],
                avg_wind_kmh=round(sum(x["wind"] for x in blk) / len(blk), 1),
                avg_temp_c=round(sum(x["temp"] for x in blk) / len(blk), 1),
                avg_humidity_pct=round(sum(x["rh"] for x in blk) / len(blk), 0),
                max_rain_prob_pct=round(max(x["rain_prob"] for x in blk), 0),
                score=round(mean_score, 3),
                reason_keys=[
                    {"key": blk[0]["period_key"], "params": {}},
                    {"key": "wx.win_outside_bee_hours", "params": {}},
                    {
                        "key": "wx.win_metrics_ok",
                        "params": {
                            "wind": f"{sum(x['wind'] for x in blk) / len(blk):.1f}",
                            "temp": f"{sum(x['temp'] for x in blk) / len(blk):.1f}",
                            "rh": f"{sum(x['rh'] for x in blk) / len(blk):.0f}",
                            "rain_prob": f"{max(x['rain_prob'] for x in blk):.0f}",
                        },
                    },
                ],
            )
        )

    windows.sort(key=lambda w: w.score, reverse=True)
    best = sorted(windows[:max_windows], key=lambda w: w.start_iso)

    return SprayScheduleResult(
        status="windows_found",
        windows=best,
        reassess_at_iso=best[0].start_iso,
        summary_key="wx.win_found_summary",
        summary_params={
            "count": len(best),
            "first_start": datetime.fromisoformat(best[0].start_iso).strftime("%d %b %H:%M"),
            "first_end": datetime.fromisoformat(best[0].end_iso).strftime("%H:%M IST"),
        },
    )
