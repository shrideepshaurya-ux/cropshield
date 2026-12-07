"""Classification evaluation metrics, confusion matrix plotting, and TEST_DONE lock."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix."""
    y_pred = np.argmax(probs, axis=1)
    labels_idx = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    per_class = {
        cls: {
            "precision": float(report[cls]["precision"]),
            "recall": float(report[cls]["recall"]),
            "f1": float(report[cls]["f1-score"]),
            "support": int(report[cls]["support"]),
        }
        for cls in class_names
    }

    return {
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    output_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Save clean confusion matrix heatmap image."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_arr / row_sums

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_names = [c.replace("___", "\n") for c in class_names]
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(short_names, fontsize=7.5)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title(title)

    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = int(cm_arr[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def is_test_locked(lock_path: Path) -> bool:
    """Return True if the one-time test evaluation lock flag exists."""
    return lock_path.is_file()


def assert_test_unlocked(lock_path: Path) -> None:
    """Block repeated test-split runs once TEST_DONE has been written."""
    if is_test_locked(lock_path):
        raise RuntimeError(
            f"Test split is LOCKED by '{lock_path}'. Section 5 permits running the "
            "held-out test split once at the end. Remove the flag manually only if "
            "performing a deliberate full reset."
        )


def write_test_lock(lock_path: Path, metadata: dict[str, Any]) -> None:
    """Create TEST_DONE flag file recording timestamp and summary."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
    }
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
