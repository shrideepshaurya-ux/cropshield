"""Step 6: Out-of-distribution (OOD) scoring, metrics (AUROC/AUPR/FPR@95), and gating."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.calibration.temperature_scaling import softmax_logits
from src.uncertainty.entropy import normalized_entropy


def compute_energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute free-energy OOD score E(x; T) = -T * logsumexp(z / T).

    Higher (less negative) values indicate higher OOD likelihood.
    """
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    m = np.max(z, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(z - m), axis=1))
    return -float(temperature) * lse


def fit_reliability_thresholds(
    id_val_logits: np.ndarray,
    temperature: float = 1.0,
    target_id_tpr: float = 0.95,
) -> dict[str, float]:
    """Fit OOD energy & entropy abstention thresholds using validation/calibration ID data only."""
    probs = softmax_logits(id_val_logits, temperature=temperature)
    ent = normalized_entropy(probs)
    energy = compute_energy_score(id_val_logits, temperature=temperature)
    conf = np.max(probs, axis=1)

    # Set thresholds so `target_id_tpr` fraction of clean ID validation samples pass
    q = float(np.clip(target_id_tpr, 0.5, 0.999))
    max_norm_entropy = float(np.quantile(ent, q))
    max_ood_energy = float(np.quantile(energy, q))
    min_confidence = float(np.quantile(conf, 1.0 - q))

    return {
        "max_normalized_entropy": max_norm_entropy,
        "max_ood_energy": max_ood_energy,
        "min_confidence": min_confidence,
        "target_id_tpr": q,
    }


def evaluate_ood_detection(
    id_logits: np.ndarray,
    ood_logits: np.ndarray,
    temperature: float = 1.0,
    target_tpr: float = 0.95,
) -> dict[str, Any]:
    """Evaluate OOD detection using energy score and negative MSP (AUROC, AUPR, FPR@95TPR)."""
    if len(id_logits) == 0 or len(ood_logits) == 0:
        raise ValueError("Both ID and OOD logit arrays must be non-empty.")

    # Label 1 = ID, 0 = OOD (or conversely 1 = OOD; compute AUROC cleanly for OOD=1)
    y_ood = np.concatenate([np.zeros(len(id_logits), dtype=int), np.ones(len(ood_logits), dtype=int)])

    id_energy = compute_energy_score(id_logits, temperature=temperature)
    ood_energy = compute_energy_score(ood_logits, temperature=temperature)
    energy_scores = np.concatenate([id_energy, ood_energy])

    id_probs = softmax_logits(id_logits, temperature=temperature)
    ood_probs = softmax_logits(ood_logits, temperature=temperature)
    neg_msp_scores = np.concatenate([-np.max(id_probs, axis=1), -np.max(ood_probs, axis=1)])

    def _metrics_for_score(scores: np.ndarray) -> dict[str, float]:
        auroc = float(roc_auc_score(y_ood, scores))
        aupr = float(average_precision_score(y_ood, scores))
        # FPR of OOD misclassified as ID when TPR(ID retained) >= target_tpr:
        # Equivalently, using y_id = 1 - y_ood and score_id = -scores:
        fpr_id, tpr_id, _ = roc_curve(1 - y_ood, -scores)
        idx = int(np.searchsorted(tpr_id, target_tpr, side="left"))
        idx = min(idx, len(fpr_id) - 1)
        return {
            "auroc": auroc,
            "aupr": aupr,
            "fpr_at_95_id_tpr": float(fpr_id[idx]),
        }

    return {
        "num_id": int(len(id_logits)),
        "num_ood": int(len(ood_logits)),
        "energy": _metrics_for_score(energy_scores),
        "neg_msp": _metrics_for_score(neg_msp_scores),
    }


def check_reliability_gate(
    logits_1d: np.ndarray,
    temperature: float,
    max_normalized_entropy: float,
    min_confidence: float,
    max_ood_energy: float,
) -> dict[str, Any]:
    """Evaluate single-sample reliability and OOD gate before releasing guidance."""
    logits_2d = np.asarray(logits_1d, dtype=np.float64).reshape(1, -1)
    probs = softmax_logits(logits_2d, temperature=temperature)[0]
    norm_ent = float(normalized_entropy(probs.reshape(1, -1))[0])
    conf = float(np.max(probs))
    energy = float(compute_energy_score(logits_2d, temperature=temperature)[0])

    reasons: list[str] = []
    reason_keys: list[dict[str, Any]] = []
    if norm_ent > max_normalized_entropy:
        reasons.append(f"high_predictive_entropy ({norm_ent:.3f} > {max_normalized_entropy:.3f})")
        reason_keys.append({"key": "ood.high_entropy", "params": {"val": f"{norm_ent:.3f}", "max": f"{max_normalized_entropy:.3f}"}})
    if conf < min_confidence:
        reasons.append(f"low_calibrated_confidence ({conf:.3f} < {min_confidence:.3f})")
        reason_keys.append({"key": "ood.low_conf", "params": {"val": f"{conf:.3f}", "min": f"{min_confidence:.3f}"}})
    if energy > max_ood_energy:
        reasons.append(f"high_ood_energy ({energy:.2f} > {max_ood_energy:.2f})")
        reason_keys.append({"key": "ood.high_energy", "params": {"val": f"{energy:.2f}", "max": f"{max_ood_energy:.2f}"}})

    passed = len(reasons) == 0
    return {
        "reliable": passed,
        "abstain": not passed,
        "reasons": reasons,
        "reason_keys": reason_keys,
        "calibrated_confidence": conf,
        "normalized_entropy": norm_ent,
        "ood_energy": energy,
        "probs": probs,
        "message_key": "ood.passed" if passed else "ood.failed",
        "message_params": {},
        "message": (
            "Prediction passed reliability and OOD checks."
            if passed
            else "Retake the photo or seek expert verification: " + "; ".join(reasons) + "."
        ),
    }
