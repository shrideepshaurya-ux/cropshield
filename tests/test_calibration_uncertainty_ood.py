"""Unit tests for temperature scaling, TEST_DONE lock, uncertainty, and OOD gating."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.calibration.temperature_scaling import (
    compute_brier_score,
    compute_ece,
    fit_temperature,
    plot_reliability_diagram,
    softmax_logits,
)
from src.evaluation.classification_metrics import (
    assert_test_unlocked,
    compute_classification_metrics,
    write_test_lock,
)
from src.ood.detector import (
    check_reliability_gate,
    evaluate_ood_detection,
    fit_reliability_thresholds,
)
from src.uncertainty.entropy import compute_risk_coverage_curve, normalized_entropy


def test_temperature_scaling_improves_overconfident_logits(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 4, size=300)
    logits = rng.normal(0.0, 1.5, size=(300, 4))
    # Overconfident logits with occasional errors
    for i, y in enumerate(labels):
        if i % 6 == 0:
            logits[i, (y + 1) % 4] += 6.0
        else:
            logits[i, y] += 6.0

    fit_res = fit_temperature(logits, labels)
    assert fit_res["temperature"] > 1.0
    assert fit_res["nll_after"] <= fit_res["nll_before"]
    assert fit_res["ece_after"] <= fit_res["ece_before"]

    raw_probs = softmax_logits(logits, 1.0)
    cal_probs = softmax_logits(logits, fit_res["temperature"])
    assert compute_brier_score(cal_probs, labels) <= compute_brier_score(raw_probs, labels)
    assert compute_ece(cal_probs, labels)["ece"] >= 0.0

    out_png = tmp_path / "reliability.png"
    plot_reliability_diagram(raw_probs, cal_probs, labels, out_png)
    assert out_png.is_file()


def test_test_lock_flag_blocks_second_run(tmp_path: Path) -> None:
    lock_file = tmp_path / "TEST_DONE"
    assert_test_unlocked(lock_file)
    write_test_lock(lock_file, {"test_accuracy": 0.99})
    with pytest.raises(RuntimeError, match="LOCKED"):
        assert_test_unlocked(lock_file)


def test_ood_metrics_thresholds_and_risk_coverage() -> None:
    rng = np.random.default_rng(42)
    # ID logits have high peak around 8.0; OOD logits are flat near 0.0
    id_labels = rng.integers(0, 4, size=200)
    id_logits = rng.normal(0.0, 0.5, size=(200, 4))
    for i, y in enumerate(id_labels):
        id_logits[i, y] += 8.0
    ood_logits = rng.normal(0.0, 0.5, size=(100, 4))

    thresholds = fit_reliability_thresholds(id_logits, temperature=1.0, target_id_tpr=0.95)
    ood_metrics = evaluate_ood_detection(id_logits, ood_logits, temperature=1.0)
    assert ood_metrics["energy"]["auroc"] > 0.95
    assert ood_metrics["neg_msp"]["auroc"] > 0.95

    gate_id = check_reliability_gate(id_logits[0], temperature=1.0, ** {k: thresholds[k] for k in ("max_normalized_entropy", "min_confidence", "max_ood_energy")})
    gate_ood = check_reliability_gate(ood_logits[0], temperature=1.0, ** {k: thresholds[k] for k in ("max_normalized_entropy", "min_confidence", "max_ood_energy")})
    assert gate_id["reliable"] is True
    assert gate_ood["abstain"] is True

    probs = softmax_logits(id_logits, 1.0)
    rc = compute_risk_coverage_curve(probs, id_labels, normalized_entropy(probs))
    assert rc["aurc"] >= 0.0

    cls_m = compute_classification_metrics(id_labels, probs, ["c0", "c1", "c2", "c3"])
    assert cls_m["accuracy"] > 0.95
