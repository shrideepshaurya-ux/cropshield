"""Unit tests for Step 10 expected-loss policy, cost sweep, and Baselines A-D benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    ACTION_INTERVENE,
    ACTION_MONITOR,
    decide_action,
    load_decision_policy_config,
)
from src.evaluation.benchmark import compare_systems_and_ablations, plot_cost_sweep

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_expected_loss_decision_policy_gates_and_weather_area_effects() -> None:
    policy_cfg = load_decision_policy_config(REPO_ROOT / "configs" / "decision_policy.yaml")
    classes = ["Grape___healthy", "Tomato___Early_blight", "Tomato___healthy"]

    # High disease confidence + large area + favorable weather -> Consider intervention
    probs_dis = np.array([0.02, 0.96, 0.02])
    res_spray = decide_action(
        probs=probs_dis,
        class_names=classes,
        quality_passed=True,
        reliability_passed=True,
        affected_area_pct=18.0,
        weather_status="favorable",
        policy_cfg=policy_cfg,
    )
    assert res_spray.action == ACTION_INTERVENE
    assert res_spray.pump_allowed is True

    # Same disease under unfavorable weather -> Delay and reassess (pump OFF)
    res_rain = decide_action(
        probs=probs_dis,
        class_names=classes,
        quality_passed=True,
        reliability_passed=True,
        affected_area_pct=18.0,
        weather_status="unfavorable",
        policy_cfg=policy_cfg,
    )
    assert res_rain.action == ACTION_DELAY
    assert res_rain.pump_allowed is False

    # Same disease with tiny affected area (< 2%) -> favors monitoring over spraying
    res_tiny = decide_action(
        probs=probs_dis,
        class_names=classes,
        quality_passed=True,
        reliability_passed=True,
        affected_area_pct=0.5,
        weather_status="favorable",
        policy_cfg=policy_cfg,
    )
    assert res_tiny.action == ACTION_MONITOR
    assert res_tiny.pump_allowed is False

    # Healthy prediction -> No spray / monitor
    probs_hlth = np.array([0.02, 0.03, 0.95])
    res_hlth = decide_action(
        probs=probs_hlth,
        class_names=classes,
        quality_passed=True,
        reliability_passed=True,
        affected_area_pct=0.2,
        weather_status="favorable",
        policy_cfg=policy_cfg,
    )
    assert res_hlth.action == ACTION_MONITOR
    assert res_hlth.pump_allowed is False

    # Unreliable / OOD -> Expert verification
    res_ood = decide_action(
        probs=probs_dis,
        class_names=classes,
        quality_passed=True,
        reliability_passed=False,
        affected_area_pct=12.0,
        weather_status="favorable",
        policy_cfg=policy_cfg,
    )
    assert res_ood.action == ACTION_EXPERT
    assert res_ood.pump_allowed is False


def test_benchmark_baselines_ablations_and_cost_sweep(tmp_path: Path) -> None:
    policy_cfg = load_decision_policy_config(REPO_ROOT / "configs" / "decision_policy.yaml")
    classes = ["Grape___healthy", "Tomato___Early_blight", "Tomato___healthy"]
    rng = np.random.default_rng(42)

    id_labels = rng.integers(0, 3, size=60)
    id_logits = rng.normal(0.0, 0.4, size=(60, 3))
    for i, y in enumerate(id_labels):
        id_logits[i, y] += 6.0

    ood_logits = rng.normal(0.0, 0.3, size=(20, 3))
    comb_logits = np.concatenate([id_logits, ood_logits], axis=0)
    comb_labels = np.concatenate([id_labels, np.full(20, -1, dtype=np.int64)])
    is_ood = np.concatenate([np.zeros(60, dtype=bool), np.ones(20, dtype=bool)])

    thresholds = {
        "max_normalized_entropy": 0.45,
        "min_confidence": 0.60,
        "max_ood_energy": -3.0,
    }
    weather_statuses = ["favorable" if i % 4 != 0 else "unfavorable" for i in range(80)]
    areas = np.full(80, 10.0)

    bench = compare_systems_and_ablations(
        logits=comb_logits,
        true_labels=comb_labels,
        is_ood=is_ood,
        class_names=classes,
        temperature=1.0,
        thresholds=thresholds,
        weather_statuses=weather_statuses,
        affected_areas=areas,
        policy_cfg=policy_cfg,
    )
    assert "E_full_proposed_framework" in bench["systems"]
    assert "wo_weather" in bench["ablations"]
    # OOD-aware full system must reduce unnecessary interventions compared to System A
    assert (
        bench["systems"]["E_full_proposed_framework"]["unnecessary_intervention_rate"]
        < bench["systems"]["A_standard_classifier"]["unnecessary_intervention_rate"]
    )
    sweep_png = tmp_path / "cost_sweep.png"
    plot_cost_sweep(bench["cost_sweep"], sweep_png)
    assert sweep_png.is_file()
