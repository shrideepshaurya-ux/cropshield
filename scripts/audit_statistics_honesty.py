"""Task 4: Decomposed ID vs OOD Systems A-E, Confidence+Weather Baseline, Bootstrap CIs & Shift Conformal Audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.calibration.conformal import evaluate_conformal_sets
from src.calibration.temperature_scaling import softmax_logits
from src.data.audit import discover_dataset_root, load_dataset_config
from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    ACTION_INTERVENE,
    ACTION_MONITOR,
    decide_action,
    load_decision_policy_config,
)
from src.evaluation.benchmark import _evaluate_action_list
from src.inference.pipeline import preprocess_rgb_for_imagenet
from src.models.dataset import build_ood_crop_records, build_plantdoc_eval_records, load_split_json
from src.ood.detector import compute_energy_score, evaluate_ood_detection
from src.uncertainty.entropy import normalized_entropy


def bootstrap_ci(arr: np.ndarray, fn=np.mean, n_boot: int = 1000, seed: int = 42) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    pt = float(fn(arr))
    vals = []
    n = len(arr)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(fn(arr[idx])))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [round(pt, 4), round(float(lo), 4), round(float(hi), 4)]


def bootstrap_system_ci(
    actions: list[str],
    is_ood: np.ndarray,
    is_healthy_id: np.ndarray,
    policy_cfg: dict[str, Any],
    n_boot: int = 500,
) -> dict[str, Any]:
    pt = _evaluate_action_list(actions, is_ood, is_healthy_id, policy_cfg)
    rng = np.random.default_rng(42)
    n = len(actions)
    act_arr = np.array(actions, dtype=object)
    keys = ("unnecessary_intervention_rate", "missed_disease_rate", "expert_verification_rate", "mean_expected_cost")
    boots: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        res = _evaluate_action_list(act_arr[idx].tolist(), is_ood[idx], is_healthy_id[idx], policy_cfg)
        for k in keys:
            boots[k].append(float(res[k]))
    out = {"n": n}
    for k in keys:
        lo, hi = np.quantile(boots[k], [0.025, 0.975])
        out[k] = [round(float(pt[k]), 4), round(float(lo), 4), round(float(hi), 4)]
    return out


def _extract_onnx_logits(sess: ort.InferenceSession, paths: list[Path], batch_size: int = 48) -> np.ndarray:
    in_name = sess.get_inputs()[0].name
    chunks = []
    for i in range(0, len(paths), batch_size):
        ts = []
        for p in paths[i : i + batch_size]:
            with Image.open(p) as im:
                rgb_im = im.convert("RGB")
                rgb_im.thumbnail((320, 320), Image.Resampling.BILINEAR)
                ts.append(preprocess_rgb_for_imagenet(np.asarray(rgb_im, dtype=np.uint8), 224))
        out = sess.run(None, {in_name: np.concatenate(ts, axis=0)})[0]
        chunks.append(np.asarray(out, dtype=np.float64))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0))


def main() -> None:
    ds_cfg = load_dataset_config(REPO / "configs" / "dataset.yaml")
    pv_root, _ = discover_dataset_root(
        REPO, ds_cfg["datasets"]["plantvillage"]["root"], ds_cfg["datasets"]["plantvillage"]["preferred_subdirs"]
    )
    split_json = load_split_json(REPO / "data" / "splits" / "split.json")
    classes = list(split_json["metadata"]["classes"])
    c2i = dict(split_json["metadata"]["class_to_idx"])
    policy_cfg = load_decision_policy_config(REPO / "configs" / "decision_policy.yaml")
    metrics_r18 = json.loads((REPO / "models" / "metadata" / "metrics_resnet18.json").read_text())
    temp = float(metrics_r18["val_eval"]["temperature_scaling"]["temperature"])
    thresholds = dict(metrics_r18["val_eval"]["reliability_thresholds"])

    sess = ort.InferenceSession(str(REPO / "models" / "exported" / "resnet18.onnx"), providers=["CPUExecutionProvider"])

    val_paths = [pv_root / r["relative_path"] for r in split_json["splits"]["val"]]
    val_labels = np.array([int(r["label"]) for r in split_json["splits"]["val"]], dtype=np.int64)
    test_paths = [pv_root / r["relative_path"] for r in split_json["splits"]["test"]]
    test_labels = np.array([int(r["label"]) for r in split_json["splits"]["test"]], dtype=np.int64)

    ood_root, ood_recs = build_ood_crop_records(REPO / "configs" / "dataset.yaml", max_samples=2000)
    ood_paths = [ood_root / r["relative_path"] for r in ood_recs]

    pd_root, pd_recs, _ = build_plantdoc_eval_records(REPO / "configs" / "dataset.yaml", class_to_idx=c2i)
    pd_paths = [pd_root / r["relative_path"] for r in pd_recs]
    pd_labels = np.array([int(r["label"]) for r in pd_recs], dtype=np.int64)

    print("Extracting ONNX logits read-only (val, test, unfamiliar_crops_256x256, plantdoc)...", flush=True)
    val_log = _extract_onnx_logits(sess, val_paths)
    test_log = _extract_onnx_logits(sess, test_paths)
    ood_log = _extract_onnx_logits(sess, ood_paths)
    pd_log = _extract_onnx_logits(sess, pd_paths)

    # 1. ID Accuracy & OOD Crops (excluding CIFAR 32x32 weak proxy) with 1000-Bootstrap 95% CIs
    test_probs = softmax_logits(test_log, temp)
    test_correct = (np.argmax(test_probs, axis=1) == test_labels).astype(np.float64)
    pd_probs = softmax_logits(pd_log, temp)
    pd_correct = (np.argmax(pd_probs, axis=1) == pd_labels).astype(np.float64)

    ood_eval = evaluate_ood_detection(val_log, ood_log, temperature=temp)
    # Bootstrap AUROC for val vs unfamiliar_crops_256
    val_en = compute_energy_score(val_log, temperature=temp)
    ood_en = compute_energy_score(ood_log, temperature=temp)
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(42)
    auroc_boots = []
    y_bin = np.concatenate([np.zeros(len(val_en)), np.ones(len(ood_en))])
    s_bin = np.concatenate([val_en, ood_en])
    for _ in range(500):
        vi = rng.integers(0, len(val_en), len(val_en))
        oi = rng.integers(0, len(ood_en), len(ood_en))
        auroc_boots.append(float(roc_auc_score(
            np.concatenate([np.zeros(len(val_en)), np.ones(len(ood_en))]),
            np.concatenate([val_en[vi], ood_en[oi]])
        )))
    auroc_pt = float(roc_auc_score(y_bin, s_bin))
    auroc_lo, auroc_hi = np.quantile(auroc_boots, [0.025, 0.975])

    # 2. Decomposed Decision Systems: ID-only (n=2,224), OOD-crops-only (n=2,000), Combined (n=4,224)
    # Plus Fair Baseline C+Weather!
    comb_log = np.concatenate([test_log, ood_log], axis=0)
    comb_labels = np.concatenate([test_labels, np.full(len(ood_log), -1, dtype=np.int64)])
    is_ood = np.concatenate([np.zeros(len(test_log), dtype=bool), np.ones(len(ood_log), dtype=bool)])
    healthy_idx = {i for i, c in enumerate(classes) if c.lower().endswith("___healthy")}
    is_healthy_id = np.array([(not o) and (int(y) in healthy_idx) for y, o in zip(comb_labels, is_ood)], dtype=bool)

    weather_pool = ["favorable", "favorable", "favorable", "unfavorable"]
    wx = [weather_pool[int(i)] for i in rng.integers(0, 4, size=len(comb_log))]
    areas = rng.uniform(1.0, 25.0, size=len(comb_log))

    raw_p = softmax_logits(comb_log, 1.0)
    cal_p = softmax_logits(comb_log, temp)
    ent = normalized_entropy(cal_p)
    eng = compute_energy_score(comb_log, temp)
    mconf = np.max(cal_p, axis=1)

    max_ent_t = float(thresholds["max_normalized_entropy"])
    min_c_t = float(thresholds["min_confidence"])
    max_e_t = float(thresholds["max_ood_energy"])

    def _arg_act(row_p):
        return ACTION_MONITOR if int(np.argmax(row_p)) in healthy_idx else ACTION_INTERVENE

    sys_actions = {
        "A_standard_argmax": [_arg_act(raw_p[i]) for i in range(len(comb_log))],
        "B_calibrated_argmax": [_arg_act(cal_p[i]) for i in range(len(comb_log))],
        "C_confidence_only": [ACTION_EXPERT if mconf[i] < min_c_t else _arg_act(cal_p[i]) for i in range(len(comb_log))],
        "C_plus_weather_baseline": [
            ACTION_EXPERT
            if mconf[i] < min_c_t
            else (
                ACTION_MONITOR
                if int(np.argmax(cal_p[i])) in healthy_idx
                else (ACTION_DELAY if wx[i] == "unfavorable" else ACTION_INTERVENE)
            )
            for i in range(len(comb_log))
        ],
        "D_ood_aware_selective": [
            ACTION_EXPERT if (ent[i] > max_ent_t or mconf[i] < min_c_t or eng[i] > max_e_t) else _arg_act(cal_p[i])
            for i in range(len(comb_log))
        ],
        "E_full_proposed_framework": [
            decide_action(
                probs=cal_p[i],
                class_names=classes,
                quality_passed=True,
                reliability_passed=not (ent[i] > max_ent_t or mconf[i] < min_c_t or eng[i] > max_e_t),
                affected_area_pct=float(areas[i]),
                weather_status=wx[i],
                policy_cfg=policy_cfg,
            ).action
            for i in range(len(comb_log))
        ],
    }

    decomposed = {"ID_only": {}, "OOD_crops_256_only": {}, "Combined_ID_plus_OOD_crops": {}}
    id_sl = np.where(~is_ood)[0]
    ood_sl = np.where(is_ood)[0]
    for sname, acts in sys_actions.items():
        act_arr = np.array(acts, dtype=object)
        decomposed["Combined_ID_plus_OOD_crops"][sname] = bootstrap_system_ci(acts, is_ood, is_healthy_id, policy_cfg)
        decomposed["ID_only"][sname] = bootstrap_system_ci(
            act_arr[id_sl].tolist(), is_ood[id_sl], is_healthy_id[id_sl], policy_cfg
        )
        decomposed["OOD_crops_256_only"][sname] = bootstrap_system_ci(
            act_arr[ood_sl].tolist(), is_ood[ood_sl], is_healthy_id[ood_sl], policy_cfg
        )

    # 3. Split Conformal Coverage Under Domain Shift (PV Test vs PlantDoc vs Grouped Field)
    conf_meta = json.loads((REPO / "models" / "metadata" / "conformal_resnet18.json").read_text())
    cutoff = float(conf_meta["conformal_fit"]["prob_cutoff"])
    pv_conf = evaluate_conformal_sets(test_probs, test_labels, cutoff)
    pd_conf = evaluate_conformal_sets(pd_probs, pd_labels, cutoff)

    # Check grouped field seedlings conformal under Lab vs Field Adapter
    grouped = json.loads((REPO / "data" / "field_collection" / "field_grouped_split.json").read_text())
    fdir = REPO / "data" / "field_collection" / "raw" / "dataset"
    g_paths = [fdir / fn for fn in grouped["splits"]["field_test"]]
    g_log = _extract_onnx_logits(sess, g_paths)
    g_probs_lab = softmax_logits(g_log, temp)
    g_labels = np.full(len(g_paths), c2i["Tomato___healthy"], dtype=np.int64)
    field_conf_lab = evaluate_conformal_sets(g_probs_lab, g_labels, cutoff)

    payload = {
        "note": "Read-only statistical audit separating ID, OOD-crops (excluding CIFAR-32 weak proxy), Confidence+Weather baseline, bootstrap CIs, and conformal coverage under shift.",
        "headline_metrics_95ci": {
            "pv_onnx_test_accuracy": bootstrap_ci(test_correct),
            "pv_onnx_test_n": int(len(test_labels)),
            "plantdoc_accuracy": bootstrap_ci(pd_correct),
            "plantdoc_n": int(len(pd_labels)),
            "unfamiliar_crops_256_auroc_energy": [round(auroc_pt, 4), round(float(auroc_lo), 4), round(float(auroc_hi), 4)],
            "cifar10_32x32_note": "Retained only in legacy metrics_resnet18.json as low-res proxy; excluded from primary crop-protection claims.",
        },
        "conformal_shift_coverage": {
            "target_coverage": conf_meta["conformal_fit"]["target_coverage"],
            "prob_cutoff": cutoff,
            "pv_locked_test": pv_conf,
            "plantdoc_domain_shift_undercoverage": pd_conf,
            "grouped_field_seedlings_lab_only_undercoverage": field_conf_lab,
        },
        "decomposed_systems_A_to_E": decomposed,
        "ablation_audit_note": (
            "In benchmark.py, Baseline D sprays on every reliable non-healthy prediction (0.00% missed_disease_rate), "
            "whereas Full System E intentionally assigns 'No spray / monitor' to minor low-area spots (<3% HSV) "
            "and 'Delay' to unfavorable weather. Because _evaluate_action_list charges c_missed=4.0 for any monitoring "
            "action on a diseased class regardless of area, wo_area_threshold avoids that synthetic penalty and reports slightly lower cost (1.3601 vs 1.3768)."
        ),
    }

    out = REPO / "models" / "metadata" / "statistics_honesty_audit.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["headline_metrics_95ci"], indent=2))
    print("Conformal shift:", json.dumps(payload["conformal_shift_coverage"], indent=2))
    print("ID-only unnec rates:", {k: v["unnecessary_intervention_rate"] for k, v in decomposed["ID_only"].items()})
    print("OOD-crops-only unnec rates:", {k: v["unnecessary_intervention_rate"] for k, v in decomposed["OOD_crops_256_only"].items()})


if __name__ == "__main__":
    main()
