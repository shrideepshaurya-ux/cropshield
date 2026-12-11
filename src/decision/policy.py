"""Step 10: Expected-loss decision policy, weather/area modulation, and cost sweep."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ACTION_MONITOR = "No spray / monitor"
ACTION_INTERVENE = "Consider intervention"
ACTION_DELAY = "Delay and reassess"
ACTION_EXPERT = "Expert verification"
ALL_ACTIONS = (ACTION_MONITOR, ACTION_INTERVENE, ACTION_DELAY, ACTION_EXPERT)

ACTION_KEY_MAP = {
    ACTION_MONITOR: "act.no_spray_monitor",
    ACTION_INTERVENE: "act.consider_intervention",
    ACTION_DELAY: "act.delay_reassess",
    ACTION_EXPERT: "act.expert_verification",
}


@dataclass
class DecisionResult:
    """Output of the risk-aware expected-loss decision policy."""

    action: str
    reasons: list[str] = field(default_factory=list)
    expected_losses: dict[str, float] = field(default_factory=dict)
    pump_allowed: bool = False
    abstained: bool = False
    p_disease: float = 0.0
    p_healthy: float = 0.0
    costs_note: str = "Cost values are illustrative only; sensitivity sweep reported separately."
    action_key: str = ""
    reason_keys: list[dict[str, Any]] = field(default_factory=list)
    costs_note_key: str = "dec.costs_note"

    def __post_init__(self) -> None:
        if not self.action_key:
            self.action_key = ACTION_KEY_MAP.get(self.action, "act.expert_verification")


def load_decision_policy_config(config_path: Path) -> dict[str, Any]:
    """Load decision policy YAML configuration."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or "illustrative_costs" not in data:
        raise ValueError(f"Invalid decision policy config at {config_path}")
    return data


def _healthy_probability(probs: np.ndarray, class_names: list[str]) -> float:
    healthy_indices = [i for i, c in enumerate(class_names) if c.lower().endswith("___healthy")]
    if not healthy_indices:
        return 0.0
    return float(np.sum(probs[healthy_indices]))


def decide_action(
    probs: np.ndarray | None,
    class_names: list[str],
    quality_passed: bool,
    reliability_passed: bool,
    affected_area_pct: float | None,
    weather_status: str,  # "favorable", "unfavorable", or "unknown"
    weather_reasons: list[str] | None = None,
    quality_message: str = "",
    reliability_message: str = "",
    policy_cfg: dict[str, Any] | None = None,
    missed_disease_cost_override: float | None = None,
    weather_reason_keys: list[dict[str, Any]] | None = None,
    quality_reason_keys: list[dict[str, Any]] | None = None,
    reliability_reason_keys: list[dict[str, Any]] | None = None,
) -> DecisionResult:
    """Choose one of the four actions using quality/reliability gates + expected-loss minimization."""
    # Gate 1: Image quality check failed -> do not classify or spray
    if not quality_passed or probs is None:
        q_keys = list(quality_reason_keys) if quality_reason_keys else [{"key": "dec.quality_fail", "params": {}}]
        return DecisionResult(
            action=ACTION_DELAY,
            action_key=ACTION_KEY_MAP[ACTION_DELAY],
            reasons=[quality_message or "Image quality failed: retake the photo before any decision."],
            reason_keys=q_keys,
            expected_losses={},
            pump_allowed=False,
            abstained=True,
        )

    # Gate 2: Reliability / OOD gate failed -> Abstain -> Expert verification
    if not reliability_passed:
        r_keys = (
            list(reliability_reason_keys)
            if reliability_reason_keys
            else [{"key": "dec.reliability_fail", "params": {}}]
        )
        return DecisionResult(
            action=ACTION_EXPERT,
            action_key=ACTION_KEY_MAP[ACTION_EXPERT],
            reasons=[
                reliability_message
                or "Reliability/OOD check failed: retake the photo or seek expert verification."
            ],
            reason_keys=r_keys,
            expected_losses={},
            pump_allowed=False,
            abstained=True,
        )

    costs = dict((policy_cfg or {}).get("illustrative_costs", {}))
    area_cfg = dict((policy_cfg or {}).get("area_thresholds", {}))

    c_spray_base = float(costs.get("spray_application_cost", 0.85))
    c_unnec = float(costs.get("unnecessary_spray_on_healthy", 0.65))
    c_missed = float(
        missed_disease_cost_override
        if missed_disease_cost_override is not None
        else costs.get("missed_disease_base", 4.0)
    )
    c_weather_pen = float(costs.get("intervention_weather_washoff_penalty", 2.2))
    c_delay_dis = float(costs.get("delay_reassess_on_disease", 1.15))
    c_delay_hlth = float(costs.get("delay_reassess_on_healthy", 0.15))
    c_expert = float(costs.get("expert_verification_cost", 1.60))

    monitor_below = float(area_cfg.get("monitor_below_pct", 2.0))
    min_area_mult = float(area_cfg.get("min_area_multiplier", 0.18))

    p_arr = np.asarray(probs, dtype=np.float64)
    p_healthy = float(np.clip(_healthy_probability(p_arr, class_names), 0.0, 1.0))
    p_disease = float(np.clip(1.0 - p_healthy, 0.0, 1.0))

    # Affected area modulates effective severity loss when area is very small (favors monitoring)
    if affected_area_pct is not None and affected_area_pct < monitor_below:
        area_factor = min_area_mult
    elif affected_area_pct is not None and affected_area_pct >= 15.0:
        area_factor = 1.25
    else:
        area_factor = 1.0

    # Expected loss per action given posterior (p_disease, p_healthy) and weather state
    weather_penalty = (
        c_weather_pen
        if weather_status == "unfavorable"
        else (0.8 * c_weather_pen if weather_status == "unknown" else 0.0)
    )

    delay_area_factor = max(min(area_factor, 1.1), 0.75)
    loss_monitor = p_disease * (c_missed * area_factor)
    loss_intervene = c_spray_base + p_healthy * c_unnec + weather_penalty
    loss_delay = p_disease * (c_delay_dis * delay_area_factor) + p_healthy * c_delay_hlth
    loss_expert = c_expert

    expected_losses = {
        ACTION_MONITOR: round(loss_monitor, 4),
        ACTION_INTERVENE: round(loss_intervene, 4),
        ACTION_DELAY: round(loss_delay, 4),
        ACTION_EXPERT: round(loss_expert, 4),
    }

    best_action = min(ALL_ACTIONS, key=lambda act: expected_losses[act])

    # Explicit safety override: unfavorable or unknown weather never permits immediate intervention
    reasons: list[str] = []
    reason_keys: list[dict[str, Any]] = []
    if best_action == ACTION_INTERVENE and weather_status != "favorable":
        best_action = ACTION_DELAY
        reasons.append(
            "Weather is unfavorable or unknown — shifting immediate intervention to 'Delay and reassess'."
        )
        reason_keys.append({"key": "dec.weather_override", "params": {}})

    top_idx = int(np.argmax(p_arr))
    top_class = class_names[top_idx]
    top_prob = float(p_arr[top_idx])
    if best_action == ACTION_INTERVENE and "virus" in top_class.casefold():
        best_action = ACTION_EXPERT
        reasons.append("Suspected viral disease. Seek expert verification before any treatment.")
        reason_keys.append({"key": "dec.viral_review", "params": {}})

    reasons.append(
        f"Top calibrated class: {top_class} ({top_prob:.1%}); total disease probability={p_disease:.1%}."
    )
    reason_keys.append(
        {
            "key": "dec.top_class",
            "params": {
                "class_id": top_class,
                "prob_pct": round(top_prob * 100.0, 1),
                "disease_pct": round(p_disease * 100.0, 1),
            },
        }
    )
    if affected_area_pct is not None:
        if affected_area_pct < monitor_below and p_disease > 0.5:
            reasons.append(
                f"Rough affected leaf area is small ({affected_area_pct:.2f}% < {monitor_below:.1f}%), favoring monitoring."
            )
            reason_keys.append(
                {
                    "key": "dec.area_small",
                    "params": {
                        "area_pct": round(float(affected_area_pct), 2),
                        "threshold_pct": round(float(monitor_below), 1),
                    },
                }
            )
        else:
            reasons.append(f"Rough unvalidated affected area: {affected_area_pct:.2f}%.")
            reason_keys.append(
                {
                    "key": "dec.area_general",
                    "params": {"area_pct": round(float(affected_area_pct), 2)},
                }
            )
    if weather_reasons:
        reasons.extend(weather_reasons)
    if weather_reason_keys:
        reason_keys.extend(weather_reason_keys)

    return DecisionResult(
        action=best_action,
        action_key=ACTION_KEY_MAP[best_action],
        reasons=reasons,
        reason_keys=reason_keys,
        expected_losses=expected_losses,
        pump_allowed=(best_action == ACTION_INTERVENE),
        abstained=False,
        p_disease=round(p_disease, 4),
        p_healthy=round(p_healthy, 4),
    )


def run_cost_ratio_sweep(
    probs_matrix: np.ndarray,
    true_labels: np.ndarray,
    class_names: list[str],
    reliability_flags: np.ndarray,
    weather_statuses: list[str],
    affected_areas: np.ndarray | None,
    policy_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Sweep missed_disease / unnecessary_spray cost ratios on evaluated dataset."""
    ratios = list(policy_cfg.get("sweep_ratios", [1.0, 2.0, 4.0, 6.0, 8.0, 12.0]))
    healthy_set = {i for i, c in enumerate(class_names) if c.lower().endswith("___healthy")}
    c_spray_base = float(policy_cfg["illustrative_costs"].get("spray_application_cost", 0.85))
    c_unnec = float(policy_cfg["illustrative_costs"].get("unnecessary_spray_on_healthy", 0.65))
    c_healthy_spray = c_spray_base + c_unnec

    rows: list[dict[str, Any]] = []
    for ratio in ratios:
        missed_cost = float(ratio) * c_spray_base
        intervene_on_healthy = 0
        healthy_count = 0
        missed_disease = 0
        disease_count = 0
        expert_count = 0
        delay_count = 0
        monitor_count = 0
        intervene_count = 0
        total_realized_cost = 0.0

        for idx in range(len(probs_matrix)):
            y = int(true_labels[idx])
            is_healthy = y in healthy_set
            if is_healthy:
                healthy_count += 1
            else:
                disease_count += 1

            area = float(affected_areas[idx]) if affected_areas is not None else 10.0
            res = decide_action(
                probs=probs_matrix[idx],
                class_names=class_names,
                quality_passed=True,
                reliability_passed=bool(reliability_flags[idx]),
                affected_area_pct=area,
                weather_status=weather_statuses[idx],
                policy_cfg=policy_cfg,
                missed_disease_cost_override=missed_cost,
            )

            if res.action == ACTION_INTERVENE:
                intervene_count += 1
                total_realized_cost += c_healthy_spray if is_healthy else c_spray_base
                if is_healthy:
                    intervene_on_healthy += 1
            elif res.action == ACTION_MONITOR:
                monitor_count += 1
                if not is_healthy:
                    missed_disease += 1
                    total_realized_cost += missed_cost
            elif res.action == ACTION_DELAY:
                delay_count += 1
                total_realized_cost += (
                    float(policy_cfg["illustrative_costs"].get("delay_reassess_on_healthy", 0.15))
                    if is_healthy
                    else float(policy_cfg["illustrative_costs"].get("delay_reassess_on_disease", 1.2))
                )
            elif res.action == ACTION_EXPERT:
                expert_count += 1
                total_realized_cost += float(
                    policy_cfg["illustrative_costs"].get("expert_verification_cost", 0.85)
                )

        n = max(len(probs_matrix), 1)
        rows.append(
            {
                "cost_ratio": float(ratio),
                "unnecessary_intervention_rate": intervene_on_healthy / max(healthy_count, 1),
                "missed_disease_rate": missed_disease / max(disease_count, 1),
                "expert_verification_rate": expert_count / n,
                "delay_rate": delay_count / n,
                "monitor_rate": monitor_count / n,
                "intervention_rate": intervene_count / n,
                "mean_expected_cost": total_realized_cost / n,
            }
        )

    return rows
