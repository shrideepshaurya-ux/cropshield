"""Step 6: Predictive entropy, selective prediction risk-coverage, and abstention."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon predictive entropy H(p) in nats for each row."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute predictive entropy normalized into [0, 1] by log(num_classes)."""
    num_classes = probs.shape[1]
    denom = float(np.log(max(num_classes, 2)))
    return predictive_entropy(probs) / denom


def max_confidence(probs: np.ndarray) -> np.ndarray:
    """Maximum calibrated softmax probability per sample."""
    return np.max(np.asarray(probs, dtype=np.float64), axis=1)


def compute_risk_coverage_curve(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty_scores: np.ndarray | None = None,
    num_thresholds: int = 50,
) -> dict[str, Any]:
    """Compute selective prediction coverage and selective risk across thresholds.

    Lower uncertainty_scores indicate higher confidence/reliability. If omitted,
    normalized predictive entropy is used.
    """
    preds = np.argmax(probs, axis=1)
    errors = (preds != labels).astype(np.float64)
    scores = normalized_entropy(probs) if uncertainty_scores is None else np.asarray(uncertainty_scores, dtype=np.float64)

    quantiles = np.linspace(0.05, 1.0, num_thresholds)
    thresholds = np.quantile(scores, quantiles)

    coverages: list[float] = []
    selective_risks: list[float] = []
    thresholds_used: list[float] = []

    for thr in thresholds:
        mask = scores <= thr
        cov = float(np.mean(mask))
        if cov <= 0.0:
            continue
        risk = float(np.mean(errors[mask]))
        coverages.append(cov)
        selective_risks.append(risk)
        thresholds_used.append(float(thr))

    # Area under risk-coverage curve (AURC) via trapezoidal rule over sorted coverages
    if len(coverages) >= 2:
        order = np.argsort(coverages)
        aurc = float(np.trapezoid(np.array(selective_risks)[order], np.array(coverages)[order]))
    else:
        aurc = float(selective_risks[0]) if selective_risks else 0.0

    return {
        "coverages": coverages,
        "selective_risks": selective_risks,
        "thresholds": thresholds_used,
        "full_coverage_risk": float(np.mean(errors)),
        "aurc": aurc,
    }


def plot_risk_coverage_curve(
    rc_data: dict[str, Any],
    output_path: Path,
    title: str = "Selective Prediction Risk-Coverage Curve",
) -> None:
    """Save risk-coverage curve plot."""
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot(
        rc_data["coverages"],
        rc_data["selective_risks"],
        linewidth=2.2,
        color="#2b8cbe",
        label=f"AURC = {rc_data['aurc']:.4f}",
    )
    ax.axhline(
        rc_data["full_coverage_risk"],
        linestyle="--",
        color="#636363",
        label=f"Full coverage error = {rc_data['full_coverage_risk']:.4f}",
    )
    ax.set_xlabel("Coverage (Fraction Accepted Without Abstention)")
    ax.set_ylabel("Selective Risk (Error Rate Among Accepted)")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, max(max(rc_data["selective_risks"], default=0.1) * 1.15, 0.05))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
