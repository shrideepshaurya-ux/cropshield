"""Section 8 benchmark: Baselines A-D, Full Proposed Framework, and Ablations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.calibration.temperature_scaling import softmax_logits
from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    ACTION_INTERVENE,
    ACTION_MONITOR,
    decide_action,
    run_cost_ratio_sweep,
)
from src.ood.detector import compute_energy_score
from src.uncertainty.entropy import normalized_entropy


def _evaluate_action_list(
    actions: list[str],
    is_ood: np.ndarray,
    is_healthy_id: np.ndarray,
    policy_cfg: dict[str, Any],
) -> dict[str, float]:
    """Compute Section 8 decision metrics over ID + OOD evaluation instances."""
    costs = policy_cfg["illustrative_costs"]
    c_spray_base = float(costs.get("spray_application_cost", 0.85))
    c_unnec_hlth = c_spray_base + float(costs.get("unnecessary_spray_on_healthy", 0.65))
    c_unnec_ood = c_spray_base + float(costs.get("unnecessary_spray_on_ood", 1.5))
    c_missed = float(costs.get("missed_disease_base", 4.0))
    c_delay_hlth = float(costs.get("delay_reassess_on_healthy", 0.15))
    c_delay_dis = float(costs.get("delay_reassess_on_disease", 1.15))
    c_expert = float(costs.get("expert_verification_cost", 1.60))

    non_disease_mask = is_ood | is_healthy_id
    disease_mask = ~non_disease_mask

    n_non_dis = int(np.sum(non_disease_mask))
    n_dis = int(np.sum(disease_mask))
    n = max(len(actions), 1)

    unnec_intervene = 0
    missed_disease = 0
    expert_ver = 0
    total_cost = 0.0

    for idx, act in enumerate(actions):
        if act == ACTION_EXPERT:
            expert_ver += 1
            total_cost += c_expert
        elif act == ACTION_INTERVENE:
            if is_ood[idx]:
                unnec_intervene += 1
                total_cost += c_unnec_ood
            elif is_healthy_id[idx]:
                unnec_intervene += 1
                total_cost += c_unnec_hlth
            else:
                total_cost += c_spray_base
        elif act == ACTION_MONITOR:
            if disease_mask[idx]:
                missed_disease += 1
                total_cost += c_missed
        elif act == ACTION_DELAY:
            if disease_mask[idx]:
                total_cost += c_delay_dis
            elif is_healthy_id[idx]:
                total_cost += c_delay_hlth
            else:
                total_cost += c_delay_hlth

    return {
        "unnecessary_intervention_rate": unnec_intervene / max(n_non_dis, 1),
        "missed_disease_rate": missed_disease / max(n_dis, 1),
        "expert_verification_rate": expert_ver / n,
        "mean_expected_cost": total_cost / n,
        "num_samples": len(actions),
    }


def compare_systems_and_ablations(
    logits: np.ndarray,
    true_labels: np.ndarray,
    is_ood: np.ndarray,
    class_names: list[str],
    temperature: float,
    thresholds: dict[str, float],
    weather_statuses: list[str],
    affected_areas: np.ndarray,
    policy_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Baselines A-D, Full Proposed System, and Section 8 ablations."""
    healthy_indices = {i for i, c in enumerate(class_names) if c.lower().endswith("___healthy")}
    is_healthy_id = np.array(
        [(not ood) and (int(y) in healthy_indices) for y, ood in zip(true_labels, is_ood)],
        dtype=bool,
    )

    raw_probs = softmax_logits(logits, temperature=1.0)
    cal_probs = softmax_logits(logits, temperature=temperature)
    ent = normalized_entropy(cal_probs)
    energy = compute_energy_score(logits, temperature=temperature)
    max_conf = np.max(cal_probs, axis=1)

    max_ent_thr = float(thresholds.get("max_normalized_entropy", 0.45))
    min_conf_thr = float(thresholds.get("min_confidence", 0.55))
    max_ood_thr = float(thresholds.get("max_ood_energy", -3.0))

    def _argmax_action(probs_row: np.ndarray) -> str:
        pred_cls = int(np.argmax(probs_row))
        return ACTION_MONITOR if pred_cls in healthy_indices else ACTION_INTERVENE

    # System A: Standard classifier (uncalibrated argmax)
    actions_a = [_argmax_action(raw_probs[i]) for i in range(len(logits))]

    # System B: Calibrated classifier (temp-scaled argmax)
    actions_b = [_argmax_action(cal_probs[i]) for i in range(len(logits))]

    # System C: Confidence-threshold selective classifier
    actions_c = [
        ACTION_EXPERT if max_conf[i] < min_conf_thr else _argmax_action(cal_probs[i])
        for i in range(len(logits))
    ]

    # System D: OOD-aware selective classifier (entropy + energy gate, argmax otherwise)
    actions_d = [
        ACTION_EXPERT
        if (ent[i] > max_ent_thr or max_conf[i] < min_conf_thr or energy[i] > max_ood_thr)
        else _argmax_action(cal_probs[i])
        for i in range(len(logits))
    ]

    def _run_proposed(
        use_calibration: bool = True,
        use_abstention: bool = True,
        use_ood: bool = True,
        use_weather: bool = True,
        use_area: bool = True,
        use_decision_policy: bool = True,
    ) -> list[str]:
        probs_mat = cal_probs if use_calibration else raw_probs
        ent_mat = normalized_entropy(probs_mat)
        conf_mat = np.max(probs_mat, axis=1)
        eng_mat = compute_energy_score(logits, temperature=temperature if use_calibration else 1.0)

        out_actions: list[str] = []
        for i in range(len(logits)):
            rel_ok = True
            if use_abstention:
                if ent_mat[i] > max_ent_thr or conf_mat[i] < min_conf_thr:
                    rel_ok = False
                if use_ood and eng_mat[i] > max_ood_thr:
                    rel_ok = False
            elif use_ood and eng_mat[i] > max_ood_thr:
                rel_ok = False

            if not use_decision_policy:
                if not rel_ok:
                    out_actions.append(ACTION_EXPERT)
                else:
                    out_actions.append(_argmax_action(probs_mat[i]))
                continue

            res = decide_action(
                probs=probs_mat[i],
                class_names=class_names,
                quality_passed=True,
                reliability_passed=rel_ok,
                affected_area_pct=float(affected_areas[i]) if use_area else None,
                weather_status=weather_statuses[i] if use_weather else "favorable",
                policy_cfg=policy_cfg,
            )
            out_actions.append(res.action)
        return out_actions

    systems = {
        "A_standard_classifier": _evaluate_action_list(actions_a, is_ood, is_healthy_id, policy_cfg),
        "B_calibrated_classifier": _evaluate_action_list(actions_b, is_ood, is_healthy_id, policy_cfg),
        "C_confidence_selective": _evaluate_action_list(actions_c, is_ood, is_healthy_id, policy_cfg),
        "D_ood_aware_selective": _evaluate_action_list(actions_d, is_ood, is_healthy_id, policy_cfg),
        "E_full_proposed_framework": _evaluate_action_list(
            _run_proposed(), is_ood, is_healthy_id, policy_cfg
        ),
    }

    ablations = {
        "full_framework": systems["E_full_proposed_framework"],
        "wo_calibration": _evaluate_action_list(
            _run_proposed(use_calibration=False), is_ood, is_healthy_id, policy_cfg
        ),
        "wo_abstention": _evaluate_action_list(
            _run_proposed(use_abstention=False), is_ood, is_healthy_id, policy_cfg
        ),
        "wo_ood_check": _evaluate_action_list(
            _run_proposed(use_ood=False), is_ood, is_healthy_id, policy_cfg
        ),
        "wo_weather": _evaluate_action_list(
            _run_proposed(use_weather=False), is_ood, is_healthy_id, policy_cfg
        ),
        "wo_area_threshold": _evaluate_action_list(
            _run_proposed(use_area=False), is_ood, is_healthy_id, policy_cfg
        ),
        "wo_decision_policy": _evaluate_action_list(
            _run_proposed(use_decision_policy=False), is_ood, is_healthy_id, policy_cfg
        ),
    }

    # Cost sweep on ID samples (where true class label is valid)
    id_mask = ~is_ood
    rel_flags_id = np.array(
        [
            not (ent[i] > max_ent_thr or max_conf[i] < min_conf_thr or energy[i] > max_ood_thr)
            for i in np.where(id_mask)[0]
        ],
        dtype=bool,
    )
    sweep_rows = run_cost_ratio_sweep(
        probs_matrix=cal_probs[id_mask],
        true_labels=true_labels[id_mask],
        class_names=class_names,
        reliability_flags=rel_flags_id,
        weather_statuses=[weather_statuses[i] for i in np.where(id_mask)[0]],
        affected_areas=affected_areas[id_mask],
        policy_cfg=policy_cfg,
    )

    return {
        "systems": systems,
        "ablations": ablations,
        "cost_sweep": sweep_rows,
    }


def plot_cost_sweep(sweep_rows: list[dict[str, Any]], output_path: Path) -> None:
    """Plot sensitivity sweep over illustrative missed-disease / unnecessary-spray cost ratios."""
    ratios = [r["cost_ratio"] for r in sweep_rows]
    unnec = [r["unnecessary_intervention_rate"] for r in sweep_rows]
    missed = [r["missed_disease_rate"] for r in sweep_rows]
    expert = [r["expert_verification_rate"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.plot(ratios, unnec, marker="o", label="Unnecessary intervention rate")
    ax.plot(ratios, missed, marker="s", label="Missed disease rate")
    ax.plot(ratios, expert, marker="^", label="Expert verification rate")
    ax.set_xlabel("Cost Ratio (Missed Disease / Unnecessary Spray) [Illustrative]")
    ax.set_ylabel("Rate")
    ax.set_title("Decision Policy Cost Sensitivity Sweep")
    ax.grid(alpha=0.3)
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
