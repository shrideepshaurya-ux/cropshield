"""Fit & evaluate 512-d L2-normalized Indian Field Calibration Adapter (no PyTorch needed)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.calibration.temperature_scaling import softmax_logits
from src.data.audit import discover_dataset_root, load_dataset_config
from src.inference.explainability import (
    _build_float_value_info,
    _encode_proto_fields,
    _parse_proto_fields,
)
from src.inference.pipeline import preprocess_rgb_for_imagenet
from src.models.dataset import build_plantdoc_eval_records, load_split_json
from src.uncertainty.entropy import normalized_entropy


def _patch_for_logits_and_embedding(onnx_bytes: bytes) -> bytes:
    model_fields = _parse_proto_fields(onnx_bytes)
    graph_idx = next(i for i, (fn, _, _) in enumerate(model_fields) if fn == 7)
    graph_fields = _parse_proto_fields(model_fields[graph_idx][2])
    graph_fields.append((12, 2, _build_float_value_info("/features/Flatten_output_0")))
    model_fields[graph_idx] = (7, 2, _encode_proto_fields(graph_fields))
    return _encode_proto_fields(model_fields)


def _extract_batch(sess: ort.InferenceSession, paths: list[Path], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    in_name = sess.get_inputs()[0].name
    logs, embs = [], []
    for i in range(0, len(paths), batch_size):
        tensors = []
        for p in paths[i : i + batch_size]:
            with Image.open(p) as im:
                rgb_im = im.convert("RGB")
                rgb_im.thumbnail((448, 448), Image.Resampling.BILINEAR)
                rgb = np.asarray(rgb_im, dtype=np.uint8)
            tensors.append(preprocess_rgb_for_imagenet(rgb, 224))
        out = sess.run(None, {in_name: np.concatenate(tensors, axis=0)})
        logs.append(np.asarray(out[0], dtype=np.float64))
        embs.append(np.asarray(out[1], dtype=np.float64))
    return np.concatenate(logs, axis=0), np.concatenate(embs, axis=0)


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _energy(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    return -(m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1)))


def fit_and_save() -> None:
    raw_onnx = (REPO / "models" / "exported" / "resnet18.onnx").read_bytes()
    sess = ort.InferenceSession(_patch_for_logits_and_embedding(raw_onnx), providers=["CPUExecutionProvider"])
    temp = float(json.loads((REPO / "models" / "metadata" / "temperature_resnet18.json").read_text())["temperature"])

    ds_cfg = load_dataset_config(REPO / "configs" / "dataset.yaml")
    pv_root, _ = discover_dataset_root(
        REPO,
        ds_cfg["datasets"]["plantvillage"]["root"],
        ds_cfg["datasets"]["plantvillage"]["preferred_subdirs"],
    )
    split_json = load_split_json(REPO / "data" / "splits" / "split.json")
    classes = list(split_json["metadata"]["classes"])
    c2i = dict(split_json["metadata"]["class_to_idx"])
    h_idx = c2i["Tomato___healthy"]

    field_dir = REPO / "data" / "field_collection" / "raw" / "dataset"
    early_names = {
        "img 3.jpeg", "img1.jpeg", "img10.jpeg", "img11.jpeg", "img12.jpeg", "img13.jpeg",
        "img2.jpeg", "img4.jpeg", "img5.jpeg", "img7.jpeg", "img8.jpeg", "img9.jpeg", "\u202bimg6.jpeg",
    }
    field_130 = sorted(p for p in field_dir.iterdir() if p.is_file() and p.name not in early_names)
    early_13 = sorted(p for p in field_dir.iterdir() if p.is_file() and p.name in early_names)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(field_130))
    adapt_paths = [field_130[i] for i in perm[:65]]
    ftest_paths = [field_130[i] for i in perm[65:]]

    # Save reproducible field_split.json
    split_manifest = {
        "seed": 42,
        "source_zip": "c:/Users/welcome/Desktop/EDI/dataseT.zip",
        "total_images": len(field_130) + len(early_13),
        "field_seedlings_total": len(field_130),
        "early_nursery_set_total": len(early_13),
        "splits": {
            "field_adapt": [p.name for p in adapt_paths],
            "field_test": [p.name for p in ftest_paths],
            "early_nursery_eval": [p.name for p in early_13],
        },
    }
    (REPO / "data" / "field_collection" / "field_split.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    cal_paths = [pv_root / r["relative_path"] for r in split_json["splits"]["calibration"]]
    cal_labels = np.array([int(r["label"]) for r in split_json["splits"]["calibration"]], dtype=np.int64)
    val_paths = [pv_root / r["relative_path"] for r in split_json["splits"]["val"]]
    val_labels = np.array([int(r["label"]) for r in split_json["splits"]["val"]], dtype=np.int64)
    test_paths = [pv_root / r["relative_path"] for r in split_json["splits"]["test"]]
    test_labels = np.array([int(r["label"]) for r in split_json["splits"]["test"]], dtype=np.int64)

    audit = json.loads((REPO / "data" / "annotations" / "dataset_audit.json").read_text())
    ood_classes = list(audit["datasets"]["plantvillage"]["partition"]["ood_crop_classes"].keys())
    ood_paths = []
    for c in ood_classes[:12]:
        ood_paths.extend(sorted((pv_root / c).glob("*"))[:50])

    print("Extracting ResNet18 ONNX 512-d embeddings...", flush=True)
    cal_log, cal_emb = _extract_batch(sess, cal_paths)
    val_log, val_emb = _extract_batch(sess, val_paths)
    test_log, test_emb = _extract_batch(sess, test_paths)
    fad_log, fad_emb = _extract_batch(sess, adapt_paths)
    fte_log, fte_emb = _extract_batch(sess, ftest_paths)
    ood_log, ood_emb = _extract_batch(sess, ood_paths)
    ear_log, ear_emb = _extract_batch(sess, early_13)

    # Fit L2-normalized logistic adapter on [PlantVillage Cal (2225) + 65 Indian Field Seedlings]
    # Split field_adapt 45 train / 20 threshold-val so thresholds are never fit on test!
    X_tr = _l2(np.vstack([cal_emb, fad_emb[:45]]))
    y_tr = np.concatenate([cal_labels, np.full(45, h_idx, dtype=np.int64)])
    sw = np.ones(len(y_tr), dtype=np.float64)
    sw[len(cal_labels):] = 3.5

    clf = LogisticRegression(C=8.0, max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr, sample_weight=sw)

    # Calibrate reliability gates strictly on PV Val + 20 held-out adapt samples (97.5% ID recall)
    id_val_emb = _l2(np.vstack([val_emb, fad_emb[45:]]))
    id_val_log = clf.decision_function(id_val_emb)
    id_val_probs = softmax_logits(id_val_log, 1.0)
    id_val_ent = normalized_entropy(id_val_probs)
    id_val_e = _energy(id_val_log)
    id_val_conf = np.max(id_val_probs, axis=1)

    max_ent = float(np.quantile(id_val_ent, 0.975))
    max_e = float(np.quantile(id_val_e, 0.975))
    min_c = float(np.quantile(id_val_conf, 0.025))

    # Evaluate cleanly across all benchmarks!
    def _pred_stats(emb, raw_log):
        l_a = clf.decision_function(_l2(emb))
        p_a = softmax_logits(l_a, 1.0)
        e_a = _energy(l_a)
        ent_a = normalized_entropy(p_a)
        conf_a = np.max(p_a, axis=1)
        rel_a = (ent_a <= max_ent) & (e_a <= max_e) & (conf_a >= min_c)
        return l_a, p_a, e_a, rel_a, np.argmax(p_a, axis=1)

    _, _, e_te, rel_te, pred_te = _pred_stats(test_emb, test_log)
    _, p_fte, e_fte, rel_fte, pred_fte = _pred_stats(fte_emb, fte_log)
    _, p_ood, e_ood, rel_ood, pred_ood = _pred_stats(ood_emb, ood_log)
    _, p_ear, e_ear, rel_ear, pred_ear = _pred_stats(ear_emb, ear_log)

    orig_fte_preds = np.argmax(softmax_logits(fte_log, temp), axis=1)
    auroc_pv_ood = float(roc_auc_score(np.concatenate([np.zeros(len(e_te)), np.ones(len(e_ood))]), np.concatenate([e_te, e_ood])))
    auroc_fld_ood = float(roc_auc_score(np.concatenate([np.zeros(len(e_fte)), np.ones(len(e_ood))]), np.concatenate([e_fte, e_ood])))
    fpr_ood_pass = float(np.mean(rel_ood))  # false acceptance rate of OOD crops

    # Save weights & metrics cleanly
    np.savez(
        REPO / "models" / "metadata" / "field_adapter_resnet18.npz",
        coef=clf.coef_.astype(np.float32),
        intercept=clf.intercept_.astype(np.float32),
    )

    # Check Demo Presets cleanly too!
    preset_dir = REPO / "app" / "assets" / "demo_presets"
    preset_summary = {}
    for p in sorted(preset_dir.glob("*.jpg")):
        _, p_emb = _extract_batch(sess, [p])
        _, pr, en, rl, pd_idx = _pred_stats(p_emb, np.zeros((1, len(classes))))
        preset_summary[p.name] = {
            "pred": classes[int(pd_idx[0])],
            "prob": round(float(np.max(pr[0])), 4),
            "reliable": bool(rl[0]),
            "energy": round(float(en[0]), 2),
        }

    early_details = [
        {
            "file": early_13[i].name,
            "pred": classes[int(pred_ear[i])],
            "prob": round(float(np.max(p_ear[i])), 3),
            "reliable": bool(rel_ear[i]),
        }
        for i in range(len(early_13))
    ]

    summary = {
        "backbone": "resnet18",
        "method": "L2-normalized 512-d ONNX feature head calibrated on PlantVillage cal (2,225) + 45 adapt / 20 val real Indian field seedlings",
        "thresholds": {
            "max_normalized_entropy": max_ent,
            "max_ood_energy": max_e,
            "min_confidence": min_c,
        },
        "benchmarks": {
            "pv_locked_test_acc_before": float(np.mean(np.argmax(softmax_logits(test_log, temp), axis=1) == test_labels)),
            "pv_locked_test_acc_after": float(np.mean(pred_te == test_labels)),
            "field_heldout_65_acc_before": float(np.mean(orig_fte_preds == h_idx)),
            "field_heldout_65_acc_after": float(np.mean(pred_fte == h_idx)),
            "field_heldout_65_reliable_accept_rate": float(np.mean(rel_fte)),
            "unfamiliar_crops_auroc_pv": round(auroc_pv_ood, 4),
            "unfamiliar_crops_auroc_field": round(auroc_fld_ood, 4),
            "unfamiliar_crops_false_accept_rate": round(fpr_ood_pass, 4),
        },
        "demo_presets_check": preset_summary,
        "early_nursery_13_check": early_details,
    }
    (REPO / "models" / "metadata" / "field_adapter_resnet18.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["benchmarks"], indent=2), flush=True)
    print("DEMO PRESETS:", json.dumps(preset_summary, indent=2), flush=True)
    print("EARLY 13 SUMMARY:", dict(Counter(d["pred"] for d in early_details)), flush=True)
    for d in early_details:
        if d["file"] in ("img8.jpeg", "img13.jpeg", "img7.jpeg", "img10.jpeg"):
            print("  Notable early:", d)


if __name__ == "__main__":
    fit_and_save()
