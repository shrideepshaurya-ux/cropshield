"""Step 5: Temperature scaling calibration, ECE, Brier score, and reliability diagram."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable softmax probabilities at given temperature."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Compute mean negative log-likelihood (cross-entropy) from logits and integer labels."""
    probs = softmax_logits(logits, temperature=temperature)
    idx = np.arange(len(labels))
    chosen = np.clip(probs[idx, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared error against one-hot targets)."""
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and per-bin statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    bins: list[dict[str, Any]] = []
    n = max(len(labels), 1)

    for b in range(num_bins):
        low, high = float(bin_edges[b]), float(bin_edges[b + 1])
        if b == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count == 0:
            bins.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "count": 0,
                    "avg_confidence": None,
                    "avg_accuracy": None,
                }
            )
            continue

        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(accuracies[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )

    return {"ece": float(ece), "mce": float(mce), "bins": bins}


def fit_temperature(
    cal_logits: np.ndarray,
    cal_labels: np.ndarray,
    init_temperature: float = 1.0,
) -> dict[str, Any]:
    """Fit positive scalar temperature T on calibration logits by minimizing NLL."""
    if len(cal_logits) == 0:
        raise ValueError("Calibration logits array must not be empty.")

    def _objective(log_t: np.ndarray) -> float:
        temp = float(np.exp(log_t[0]))
        return compute_nll(cal_logits, cal_labels, temperature=temp)

    res = minimize(
        _objective,
        x0=np.array([np.log(max(init_temperature, 1e-3))], dtype=np.float64),
        method="BFGS",
    )
    best_t = float(np.clip(np.exp(res.x[0]), 0.05, 20.0))

    raw_probs = softmax_logits(cal_logits, temperature=1.0)
    cal_probs = softmax_logits(cal_logits, temperature=best_t)
    return {
        "temperature": best_t,
        "nll_before": compute_nll(cal_logits, cal_labels, temperature=1.0),
        "nll_after": compute_nll(cal_logits, cal_labels, temperature=best_t),
        "brier_before": compute_brier_score(raw_probs, cal_labels),
        "brier_after": compute_brier_score(cal_probs, cal_labels),
        "ece_before": compute_ece(raw_probs, cal_labels)["ece"],
        "ece_after": compute_ece(cal_probs, cal_labels)["ece"],
        "optimizer_success": bool(res.success),
    }


def save_temperature_metadata(path: Path, payload: dict[str, Any]) -> None:
    """Persist fitted temperature JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def plot_reliability_diagram(
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    num_bins: int = 15,
    title: str = "Reliability Diagram (Before vs After Temperature Scaling)",
) -> None:
    """Generate and save before/after calibration reliability plot."""
    raw_stats = compute_ece(raw_probs, labels, num_bins=num_bins)
    cal_stats = compute_ece(cal_probs, labels, num_bins=num_bins)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for stats, label, color, marker in (
        (raw_stats, f"Uncalibrated (ECE={raw_stats['ece']:.4f})", "#d95f02", "o"),
        (cal_stats, f"Temp-Scaled (ECE={cal_stats['ece']:.4f})", "#1b9e77", "s"),
    ):
        xs = [b["avg_confidence"] for b in stats["bins"] if b["count"] > 0]
        ys = [b["avg_accuracy"] for b in stats["bins"] if b["count"] > 0]
        if xs:
            ax.plot(xs, ys, marker=marker, linewidth=2, label=label, color=color)

    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
