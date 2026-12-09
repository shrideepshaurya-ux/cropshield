"""Split Conformal Prediction (marginal coverage guarantee) for CropShield calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def fit_split_conformal(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Fit finite-sample Split Conformal nonconformity quantile q_hat on calibration probabilities."""
    probs = np.asarray(cal_probs, dtype=np.float64)
    labels = np.asarray(cal_labels, dtype=np.int64)
    n = len(labels)
    if n == 0:
        raise ValueError("Calibration arrays must be non-empty for conformal fitting.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    true_probs = probs[np.arange(n), labels]
    scores = 1.0 - true_probs
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_hat = float(np.quantile(scores, q_level, method="higher")) if hasattr(np, "quantile") else float(np.percentile(scores, q_level * 100.0))
    prob_cutoff = max(0.0, 1.0 - q_hat)

    return {
        "alpha": float(alpha),
        "target_coverage": round(1.0 - float(alpha), 4),
        "num_calibration": int(n),
        "q_level": round(q_level, 6),
        "q_hat": float(q_hat),
        "prob_cutoff": float(prob_cutoff),
    }


def predict_conformal_set(
    probs_1d: np.ndarray,
    class_names: list[str],
    prob_cutoff: float,
    ensure_nonempty: bool = True,
) -> dict[str, Any]:
    """Build prediction set C(x) = {y : p(y|x) >= prob_cutoff} sorted by probability descending."""
    probs = np.asarray(probs_1d, dtype=np.float64).ravel()
    order = np.argsort(probs)[::-1]
    selected = [
        {
            "class_name": class_names[int(idx)],
            "probability": float(probs[int(idx)]),
        }
        for idx in order
        if float(probs[int(idx)]) >= float(prob_cutoff)
    ]
    if ensure_nonempty and not selected and len(order) > 0:
        top_i = int(order[0])
        selected = [{"class_name": class_names[top_i], "probability": float(probs[top_i])}]

    return {
        "classes": selected,
        "set_size": int(len(selected)),
        "is_singleton": len(selected) == 1,
        "is_ambiguous": len(selected) > 1,
        "prob_cutoff": float(prob_cutoff),
    }


def evaluate_conformal_sets(
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    prob_cutoff: float,
) -> dict[str, Any]:
    """Compute empirical coverage, average set size, and singleton rate on an evaluation split."""
    probs = np.asarray(test_probs, dtype=np.float64)
    labels = np.asarray(test_labels, dtype=np.int64)
    n = max(len(labels), 1)

    mask = probs >= float(prob_cutoff)
    # Empty sets fallback to argmax cleanly when counting standard LAC coverage
    sizes = np.sum(mask, axis=1)
    empty_rows = sizes == 0
    if np.any(empty_rows):
        argmax_idx = np.argmax(probs[empty_rows], axis=1)
        mask[empty_rows, argmax_idx] = True
        sizes = np.sum(mask, axis=1)

    covered = mask[np.arange(len(labels)), labels]
    return {
        "num_samples": int(len(labels)),
        "empirical_coverage": float(np.mean(covered)),
        "mean_set_size": float(np.mean(sizes)),
        "singleton_rate": float(np.mean(sizes == 1)),
        "multi_class_ambiguous_rate": float(np.mean(sizes > 1)),
    }


def load_conformal_metadata(metadata_dir: Path, backbone_name: str = "resnet18") -> dict[str, Any] | None:
    """Load fitted Split Conformal Prediction parameters if stored on disk."""
    path = metadata_dir / f"conformal_{backbone_name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
