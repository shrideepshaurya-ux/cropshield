"""Step 5, 6 & 10 CLI: Calibrate temperature, fit reliability gate, run locked test once, and benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration.temperature_scaling import (
    compute_brier_score,
    compute_ece,
    fit_temperature,
    plot_reliability_diagram,
    save_temperature_metadata,
    softmax_logits,
)
from src.data.audit import discover_dataset_root, load_dataset_config
from src.decision.policy import load_decision_policy_config
from src.evaluation.benchmark import compare_systems_and_ablations, plot_cost_sweep
from src.evaluation.classification_metrics import (
    assert_test_unlocked,
    compute_classification_metrics,
    plot_confusion_matrix,
    write_test_lock,
)
from src.models.backbones import PlantDiseaseClassifier
from src.models.dataset import (
    SplitImageDataset,
    build_eval_transforms,
    build_ood_crop_records,
    build_plantdoc_eval_records,
    load_split_json,
)
from src.ood.detector import evaluate_ood_detection, fit_reliability_thresholds
from src.uncertainty.entropy import (
    compute_risk_coverage_curve,
    normalized_entropy,
    plot_risk_coverage_curve,
)


def _extract_logits(
    model: PlantDiseaseClassifier,
    root_dir: Path,
    records: list[dict[str, Any]],
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    ds = SplitImageDataset(root_dir, records, transform=build_eval_transforms(image_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    logits_list: list[np.ndarray] = []
    labels_list: list[int] = []
    model.eval()
    with torch.no_grad():
        for images, labels, _paths in loader:
            images = images.to(device)
            out = model(images)
            logits_list.append(out.cpu().numpy())
            labels_list.extend(labels.tolist())
    return np.concatenate(logits_list, axis=0), np.array(labels_list, dtype=np.int64)


def _measure_cpu_latency_ms(model: PlantDiseaseClassifier, image_size: int = 224, runs: int = 30) -> float:
    cpu_model = model.to(torch.device("cpu")).eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    with torch.no_grad():
        for _ in range(5):
            cpu_model(dummy)
        t0 = time.perf_counter()
        for _ in range(runs):
            cpu_model(dummy)
    return float((time.perf_counter() - t0) * 1000.0 / runs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate, evaluate OOD/PlantDoc, and lock test.")
    parser.add_argument("--backbone", type=str, required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--training-config", type=Path, default=REPO_ROOT / "configs" / "training.yaml")
    parser.add_argument("--calibration-config", type=Path, default=REPO_ROOT / "configs" / "calibration.yaml")
    parser.add_argument("--policy-config", type=Path, default=REPO_ROOT / "configs" / "decision_policy.yaml")
    parser.add_argument("--plantvillage-dir", type=str, default=None)
    parser.add_argument("--plantdoc-dir", type=str, default=None)
    parser.add_argument("--run-locked-test", action="store_true", help="Run final held-out test split once and write TEST_DONE.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ds_cfg = load_dataset_config(args.dataset_config.resolve())
    tr_cfg = yaml.safe_load(args.training_config.resolve().read_text(encoding="utf-8"))
    cal_cfg = yaml.safe_load(args.calibration_config.resolve().read_text(encoding="utf-8"))
    policy_cfg = load_decision_policy_config(args.policy_config.resolve())

    lock_path = REPO_ROOT / tr_cfg["paths"]["test_lock_file"]
    if args.run_locked_test:
        assert_test_unlocked(lock_path)

    split_data = load_split_json(REPO_ROOT / ds_cfg["outputs"]["split_json"])
    classes = list(split_data["metadata"]["classes"])
    class_to_idx = dict(split_data["metadata"]["class_to_idx"])

    ckpt_path = REPO_ROOT / tr_cfg["paths"]["checkpoints_dir"] / f"{args.backbone}_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    image_size = int(ckpt.get("image_size", 224))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PlantDiseaseClassifier(args.backbone, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])

    pv_cfg = ds_cfg["datasets"]["plantvillage"]
    pv_root, _ = discover_dataset_root(
        REPO_ROOT,
        args.plantvillage_dir or pv_cfg.get("root"),
        preferred_subdirs=pv_cfg.get("preferred_subdirs"),
        kaggle_keywords=("plantvillage", "plant-village", "plant_village"),
        kaggle_input_root=Path(ds_cfg.get("kaggle_input_root", "/kaggle/input")),
    )
    if pv_root is None:
        raise FileNotFoundError("PlantVillage root not found.")

    batch_size = int(tr_cfg.get("batch_size", 32))
    val_logits, val_labels = _extract_logits(
        model, pv_root, split_data["splits"]["val"], image_size, batch_size, device
    )
    cal_logits, cal_labels = _extract_logits(
        model, pv_root, split_data["splits"]["calibration"], image_size, batch_size, device
    )

    # Fit temperature scaling strictly on calibration split
    temp_info = fit_temperature(
        cal_logits,
        cal_labels,
        init_temperature=float(cal_cfg["temperature_scaling"].get("init_temperature", 1.0)),
    )
    temperature = temp_info["temperature"]
    save_temperature_metadata(
        REPO_ROOT / tr_cfg["paths"]["metadata_dir"] / f"temperature_{args.backbone}.json",
        temp_info,
    )

    # Fit reliability thresholds strictly on validation split
    thresholds = fit_reliability_thresholds(
        val_logits,
        temperature=temperature,
        target_id_tpr=float(cal_cfg["reliability_gate"].get("target_tpr_for_ood", 0.95)),
    )
    cal_cfg["reliability_gate"].update(thresholds)
    args.calibration_config.resolve().write_text(yaml.safe_dump(cal_cfg, sort_keys=False), encoding="utf-8")

    # Val metrics + reliability plot + risk-coverage curve
    val_raw_probs = softmax_logits(val_logits, temperature=1.0)
    val_cal_probs = softmax_logits(val_logits, temperature=temperature)
    val_cls_metrics = compute_classification_metrics(val_labels, val_cal_probs, classes)
    val_ece = compute_ece(val_cal_probs, val_labels, num_bins=15)
    val_brier = compute_brier_score(val_cal_probs, val_labels)
    val_rc = compute_risk_coverage_curve(val_cal_probs, val_labels, normalized_entropy(val_cal_probs))

    reports_dir = REPO_ROOT / "experiments" / "reports"
    results_dir = REPO_ROOT / "experiments" / "results"
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_reliability_diagram(
        val_raw_probs,
        val_cal_probs,
        val_labels,
        reports_dir / f"reliability_val_{args.backbone}.png",
        title=f"Validation Reliability Diagram ({args.backbone})",
    )
    plot_risk_coverage_curve(
        val_rc,
        reports_dir / f"risk_coverage_val_{args.backbone}.png",
        title=f"Validation Risk-Coverage Curve ({args.backbone})",
    )

    # OOD crops & PlantDoc domain shift
    ood_root, ood_records = build_ood_crop_records(
        args.dataset_config.resolve(), plantvillage_override=args.plantvillage_dir, max_samples=2000
    )
    ood_metrics: dict[str, Any] = {}
    ood_logits = np.empty((0, len(classes)))
    if ood_root is not None and ood_records:
        ood_logits, _ = _extract_logits(model, ood_root, ood_records, image_size, batch_size, device)
        ood_metrics = evaluate_ood_detection(val_logits, ood_logits, temperature=temperature)

    pd_root, pd_records, pd_mapping = build_plantdoc_eval_records(
        args.dataset_config.resolve(), class_to_idx, plantdoc_override=args.plantdoc_dir
    )
    plantdoc_metrics: dict[str, Any] = {}
    if pd_root is not None and pd_records:
        pd_logits, pd_labels = _extract_logits(model, pd_root, pd_records, image_size, batch_size, device)
        pd_probs = softmax_logits(pd_logits, temperature=temperature)
        plantdoc_metrics = compute_classification_metrics(pd_labels, pd_probs, classes)
        plantdoc_metrics["coverage_note"] = pd_mapping.get("coverage_note")

    metrics_payload: dict[str, Any] = {
        "backbone": args.backbone,
        "temperature_scaling": temp_info,
        "reliability_thresholds_from_val": thresholds,
        "val_classification": val_cls_metrics,
        "val_ece_after": val_ece["ece"],
        "val_brier_after": val_brier,
        "val_aurc": val_rc["aurc"],
        "ood_metrics_val_vs_crops": ood_metrics,
        "plantdoc_domain_shift": plantdoc_metrics,
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "cpu_latency_ms": round(_measure_cpu_latency_ms(model, image_size=image_size), 2),
    }

    if args.run_locked_test:
        test_logits, test_labels = _extract_logits(
            model, pv_root, split_data["splits"]["test"], image_size, batch_size, device
        )
        test_raw_probs = softmax_logits(test_logits, temperature=1.0)
        test_cal_probs = softmax_logits(test_logits, temperature=temperature)
        test_cls = compute_classification_metrics(test_labels, test_cal_probs, classes)
        test_ece_before = compute_ece(test_raw_probs, test_labels)["ece"]
        test_ece_after = compute_ece(test_cal_probs, test_labels)["ece"]
        test_brier_before = compute_brier_score(test_raw_probs, test_labels)
        test_brier_after = compute_brier_score(test_cal_probs, test_labels)
        test_rc = compute_risk_coverage_curve(
            test_cal_probs, test_labels, normalized_entropy(test_cal_probs)
        )

        plot_confusion_matrix(
            test_cls["confusion_matrix"],
            classes,
            reports_dir / f"confusion_matrix_test_{args.backbone}.png",
            title=f"Locked Test Confusion Matrix ({args.backbone})",
        )
        plot_reliability_diagram(
            test_raw_probs,
            test_cal_probs,
            test_labels,
            reports_dir / f"reliability_test_{args.backbone}.png",
            title=f"Locked Test Reliability Diagram ({args.backbone})",
        )
        plot_risk_coverage_curve(
            test_rc,
            reports_dir / f"risk_coverage_test_{args.backbone}.png",
            title=f"Locked Test Risk-Coverage Curve ({args.backbone})",
        )

        # Combine locked test ID + OOD crops for Section 8 decision benchmark & ablations
        if len(ood_logits) > 0:
            comb_logits = np.concatenate([test_logits, ood_logits], axis=0)
            comb_labels = np.concatenate([test_labels, np.full(len(ood_logits), -1, dtype=np.int64)])
            is_ood = np.concatenate([np.zeros(len(test_logits), dtype=bool), np.ones(len(ood_logits), dtype=bool)])
        else:
            comb_logits = test_logits
            comb_labels = test_labels
            is_ood = np.zeros(len(test_logits), dtype=bool)

        rng = np.random.default_rng(42)
        weather_pool = ["favorable", "favorable", "favorable", "unfavorable"]
        weather_statuses = [weather_pool[int(i)] for i in rng.integers(0, len(weather_pool), size=len(comb_logits))]
        areas = rng.uniform(1.0, 25.0, size=len(comb_logits))

        bench = compare_systems_and_ablations(
            logits=comb_logits,
            true_labels=comb_labels,
            is_ood=is_ood,
            class_names=classes,
            temperature=temperature,
            thresholds=thresholds,
            weather_statuses=weather_statuses,
            affected_areas=areas,
            policy_cfg=policy_cfg,
        )
        plot_cost_sweep(bench["cost_sweep"], reports_dir / f"cost_sweep_{args.backbone}.png")

        metrics_payload["locked_test_classification"] = test_cls
        metrics_payload["locked_test_ece_before"] = test_ece_before
        metrics_payload["locked_test_ece_after"] = test_ece_after
        metrics_payload["locked_test_brier_before"] = test_brier_before
        metrics_payload["locked_test_brier_after"] = test_brier_after
        metrics_payload["locked_test_aurc"] = test_rc["aurc"]
        metrics_payload["decision_benchmark"] = bench

        write_test_lock(
            lock_path,
            {
                "backbone": args.backbone,
                "test_accuracy": test_cls["accuracy"],
                "test_macro_f1": test_cls["macro_f1"],
                "test_ece_after": test_ece_after,
            },
        )

    out_metrics = REPO_ROOT / tr_cfg["paths"]["metadata_dir"] / f"metrics_{args.backbone}.json"
    out_metrics.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (results_dir / f"metrics_{args.backbone}.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics to {out_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
