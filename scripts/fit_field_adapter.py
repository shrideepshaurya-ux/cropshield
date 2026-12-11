"""Fit soil-debiased 15-class Single-Site Field Adapter & 512-d Crop Gate (zero onion/test leakage)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.calibration.temperature_scaling import softmax_logits
from src.crop_gate.identify import estimate_foliar_green_pct
from src.data.audit import discover_dataset_root, load_dataset_config
from src.inference.explainability import _build_float_value_info, _encode_proto_fields, _parse_proto_fields
from src.inference.pipeline import preprocess_rgb_for_imagenet
from src.models.dataset import load_split_json
from src.ood.detector import compute_energy_score
from src.uncertainty.entropy import normalized_entropy


def _patch_for_logits_and_embedding(onnx_bytes: bytes) -> bytes:
    fields = _parse_proto_fields(onnx_bytes)
    g_idx = next(i for i, (fn, _, _) in enumerate(fields) if fn == 7)
    g_fields = _parse_proto_fields(fields[g_idx][2])
    g_fields.append((12, 2, _build_float_value_info("/features/Flatten_output_0")))
    fields[g_idx] = (7, 2, _encode_proto_fields(g_fields))
    return _encode_proto_fields(fields)


def _load_rgb(path: Path, thumb: int = 384) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((thumb, thumb), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def _foliar_aug_views(rgb: np.ndarray) -> list[np.ndarray]:
    """Generate orientation and foliar-centered crops from training seedlings (zero external data)."""
    h, w = rgb.shape[:2]
    views = [rgb, np.ascontiguousarray(rgb[:, ::-1])]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rf = rgb[:, :, 0].astype(np.float32)
    gf = rgb[:, :, 1].astype(np.float32)
    bf = rgb[:, :, 2].astype(np.float32)
    gmask = (
        (hsv[:, :, 0] >= 26)
        & (hsv[:, :, 0] <= 94)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 28)
        & ((2.0 * gf - rf - bf) > 16.0)
    )
    ys, xs = np.where(gmask)
    if len(ys) > 80:
        side = min(h, w)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        y0 = max(0, min(h - side, cy - side // 2))
        x0 = max(0, min(w - side, cx - side // 2))
        views.append(np.ascontiguousarray(rgb[y0 : y0 + side, x0 : x0 + side]))
    return views


def _extract_rgbs(sess: ort.InferenceSession, rgbs: list[np.ndarray], batch_size: int = 64, label: str = "") -> tuple[np.ndarray, np.ndarray]:
    in_name = sess.get_inputs()[0].name
    logs, embs = [], []
    for i in range(0, len(rgbs), batch_size):
        batch = np.concatenate([preprocess_rgb_for_imagenet(r, 224) for r in rgbs[i : i + batch_size]], axis=0)
        out = sess.run(None, {in_name: batch})
        logs.append(np.asarray(out[0], dtype=np.float64))
        embs.append(np.asarray(out[1], dtype=np.float64))
    if label:
        print(f"  extracted {label}: n={len(rgbs)}", flush=True)
    return np.concatenate(logs, axis=0), np.concatenate(embs, axis=0)


def _fast_pv_composite(leaf_rgb: np.ndarray, soil_rgb: np.ndarray) -> np.ndarray:
    """Fast studio-background removal using corner color distance (<1 ms/img, zero GrabCut bottleneck)."""
    lh, lw = leaf_rgb.shape[:2]
    corners = np.concatenate(
        [
            leaf_rgb[:12, :12].reshape(-1, 3),
            leaf_rgb[:12, -12:].reshape(-1, 3),
            leaf_rgb[-12:, :12].reshape(-1, 3),
            leaf_rgb[-12:, -12:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(leaf_rgb.astype(np.float32) - bg_color, axis=2)
    hsv = cv2.cvtColor(leaf_rgb, cv2.COLOR_RGB2HSV)
    fg = ((dist > 26.0) | (hsv[:, :, 1] > 48)).astype(np.float32)
    fg = cv2.GaussianBlur(fg, (5, 5), 0)[..., None]

    scale = 2 if lh < 300 else 1
    sh, sw = lh * scale, lw * scale
    bg = cv2.resize(soil_rgb, (sw, sh), interpolation=cv2.INTER_LINEAR)
    y0, x0 = (sh - lh) // 2, (sw - lw) // 2
    comp = bg.copy()
    patch = comp[y0 : y0 + lh, x0 : x0 + lw].astype(np.float32)
    comp[y0 : y0 + lh, x0 : x0 + lw] = np.clip(fg * leaf_rgb.astype(np.float32) + (1.0 - fg) * patch, 0, 255).astype(np.uint8)
    return comp


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _energy(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    return -(m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1)))


def fit_and_save() -> None:
    raw_onnx = (REPO / "models" / "exported" / "resnet18.onnx").read_bytes()
    sess = ort.InferenceSession(_patch_for_logits_and_embedding(raw_onnx), providers=["CPUExecutionProvider"])
    temp = float(json.loads((REPO / "models" / "metadata" / "temperature_resnet18.json").read_text())["temperature"])

    ds_cfg = load_dataset_config(REPO / "configs" / "dataset.yaml")
    pv_root, _ = discover_dataset_root(
        REPO, ds_cfg["datasets"]["plantvillage"]["root"], ds_cfg["datasets"]["plantvillage"]["preferred_subdirs"]
    )
    split_json = load_split_json(REPO / "data" / "splits" / "split.json")
    classes = list(split_json["metadata"]["classes"])
    c2i = dict(split_json["metadata"]["class_to_idx"])
    h_idx = c2i["Tomato___healthy"]

    # Always use the plant/plot/dhash-grouped field split!
    grouped_path = REPO / "data" / "field_collection" / "field_grouped_split.json"
    grouped = json.loads(grouped_path.read_text(encoding="utf-8"))
    fdir = REPO / "data" / "field_collection" / "raw" / "dataset"
    adapt_names = list(grouped["splits"]["field_adapt"])
    ftest_names = list(grouped["splits"]["field_test"])
    early_names = list(grouped["splits"]["early_nursery_eval"])

    # Inside adapt_names (~66), split strictly into train (~46) and threshold-val (~20), grouped sequentially!
    n_adapt_tr = max(30, int(round(0.70 * len(adapt_names))))
    adapt_tr_names = adapt_names[:n_adapt_tr]
    adapt_val_names = adapt_names[n_adapt_tr:]

    rng = np.random.default_rng(42)

    # Extract real bare-soil patches strictly from adapt_tr (ZERO test, ZERO onion!)
    soil_tr_rgbs: list[np.ndarray] = []
    for fn in adapt_tr_names:
        rgb = _load_rgb(fdir / fn, thumb=512)
        h, w = rgb.shape[:2]
        t = min(h, w) // 3
        if t < 80:
            continue
        for crop in (rgb[:t, :t], rgb[:t, w - t :], rgb[h - t :, :t], rgb[h - t :, w - t :]):
            if estimate_foliar_green_pct(crop) < 0.6:
                soil_tr_rgbs.append(crop)

    # Load PV cal + val + test
    cal_rgbs = [_load_rgb(pv_root / r["relative_path"], 256) for r in split_json["splits"]["calibration"]]
    cal_y = np.array([int(r["label"]) for r in split_json["splits"]["calibration"]], dtype=np.int64)
    val_rgbs = [_load_rgb(pv_root / r["relative_path"], 256) for r in split_json["splits"]["val"]]
    val_y = np.array([int(r["label"]) for r in split_json["splits"]["val"]], dtype=np.int64)
    test_rgbs = [_load_rgb(pv_root / r["relative_path"], 256) for r in split_json["splits"]["test"]]
    test_y = np.array([int(r["label"]) for r in split_json["splits"]["test"]], dtype=np.int64)

    # Create soil-composited training images across ALL 14 PV cal classes (~35/class = ~490)
    # so brown cracked soil never shortcuts exclusively to Tomato___healthy!
    comp_cal_rgbs, comp_cal_y = [], []
    for cls_idx in range(len(classes)):
        idx_pool = np.where(cal_y == cls_idx)[0]
        picks = rng.choice(idx_pool, size=min(35, len(idx_pool)), replace=False)
        for j, ci in enumerate(picks):
            comp_cal_rgbs.append(_fast_pv_composite(cal_rgbs[ci], soil_tr_rgbs[(cls_idx * 35 + j) % len(soil_tr_rgbs)]))
            comp_cal_y.append(cls_idx)

    # Unfamiliar PV OOD crops (strictly outside 14 Tomato/Grape classes, + composites on farm soil)
    # Use first 20/class for train, next 15/class for val-eval! ZERO onions used!
    audit = json.loads((REPO / "data" / "annotations" / "dataset_audit.json").read_text(encoding="utf-8"))
    ood_classes = list(audit["datasets"]["plantvillage"]["partition"]["ood_crop_classes"].keys())
    ood_tr_rgbs, ood_soil_tr_rgbs, ood_ev_rgbs = [], [], []
    for k_idx, oc in enumerate(ood_classes):
        paths = sorted((pv_root / oc).glob("*"))
        for p_idx, op in enumerate(paths[:20]):
            im = _load_rgb(op, 256)
            ood_tr_rgbs.append(im)
            if p_idx < 10:
                ood_soil_tr_rgbs.append(_fast_pv_composite(im, soil_tr_rgbs[(k_idx * 10 + p_idx) % len(soil_tr_rgbs)]))
        for op in paths[20:40]:
            ood_ev_rgbs.append(_load_rgb(op, 256))

    adapt_tr_single = [_load_rgb(fdir / fn, 384) for fn in adapt_tr_names]
    adapt_val_rgbs = [_load_rgb(fdir / fn, 384) for fn in adapt_val_names]
    ftest_rgbs = [_load_rgb(fdir / fn, 384) for fn in ftest_names]
    early_rgbs = [_load_rgb(fdir / fn, 384) for fn in early_names]

    print(
        f"Extracting ONNX embeddings cleanly (soil_tr={len(soil_tr_rgbs)}, comp_cal={len(comp_cal_rgbs)}, "
        f"adapt_tr={len(adapt_tr_single)}, ood_tr={len(ood_tr_rgbs)+len(ood_soil_tr_rgbs)})...",
        flush=True,
    )
    _, e_cal = _extract_rgbs(sess, cal_rgbs, label="cal")
    _, e_comp_cal = _extract_rgbs(sess, comp_cal_rgbs, label="comp_cal")
    _, e_adapt_tr = _extract_rgbs(sess, adapt_tr_single, label="adapt_tr")
    _, e_adapt_val = _extract_rgbs(sess, adapt_val_rgbs, label="adapt_val")
    _, e_soil_tr = _extract_rgbs(sess, soil_tr_rgbs, label="soil_tr")
    _, e_ood_tr = _extract_rgbs(sess, ood_tr_rgbs + ood_soil_tr_rgbs, label="ood_tr")
    _, e_ood_ev = _extract_rgbs(sess, ood_ev_rgbs, label="ood_ev")
    val_log, e_val = _extract_rgbs(sess, val_rgbs, label="val")
    test_log, e_test = _extract_rgbs(sess, test_rgbs, label="test")
    ft_log, e_ftest = _extract_rgbs(sess, ftest_rgbs, label="ftest")
    _, e_early = _extract_rgbs(sess, early_rgbs, label="early")

    # 1. Fit Soil-Debiased 15-class Adapter (0..13 = PV classes, 14 = Soil/OOD sink class)
    X_15 = _l2(np.vstack([e_cal, e_comp_cal, e_adapt_tr, e_soil_tr, e_ood_tr]))
    y_15 = np.concatenate([
        cal_y,
        np.array(comp_cal_y, dtype=np.int64),
        np.full(len(e_adapt_tr), h_idx, dtype=np.int64),
        np.full(len(e_soil_tr) + len(e_ood_tr), 14, dtype=np.int64),
    ])
    sw_15 = np.ones(len(y_15), dtype=np.float64)
    off1 = len(e_cal)
    sw_15[off1 : off1 + len(e_comp_cal)] = 2.5
    off2 = off1 + len(e_comp_cal)
    sw_15[off2 : off2 + len(e_adapt_tr)] = 4.0
    off3 = off2 + len(e_adapt_tr)
    sw_15[off3 : off3 + len(e_soil_tr)] = 1.5
    sw_15[off3 + len(e_soil_tr) :] = 0.8

    clf15 = LogisticRegression(C=10.0, max_iter=1500, random_state=42)
    clf15.fit(X_15, y_15, sample_weight=sw_15)

    # 2. Keep Crop-Identification Gate balanced on single-view adapt_tr so onions remain rejected
    crop_names = ["tomato", "grape", "bare_soil", "non_target_crop"]

    def _pv_to_crop_idx(y: int) -> int:
        return 1 if classes[int(y)].startswith("Grape___") else 0

    X_crop = _l2(np.vstack([e_cal, e_comp_cal, e_adapt_tr, e_soil_tr, e_ood_tr]))
    y_crop = np.concatenate([
        np.array([_pv_to_crop_idx(y) for y in cal_y], dtype=np.int64),
        np.array([_pv_to_crop_idx(y) for y in comp_cal_y], dtype=np.int64),
        np.zeros(len(e_adapt_tr), dtype=np.int64),
        np.full(len(e_soil_tr), 2, dtype=np.int64),
        np.full(len(e_ood_tr), 3, dtype=np.int64),
    ])
    sw_crop = np.ones(len(y_crop), dtype=np.float64)
    off2_c = len(e_cal) + len(e_comp_cal)
    sw_crop[off2_c : off2_c + len(e_adapt_tr)] = 4.0
    crop_clf = LogisticRegression(C=8.0, max_iter=1200, random_state=42)
    crop_clf.fit(X_crop, y_crop, sample_weight=sw_crop)

    # Fit balanced adapter temperature on stratified PV val + adapt_val (avoiding 100:1 PV domination)
    from src.calibration.temperature_scaling import fit_temperature

    val_sub_idx: list[int] = []
    for ci in range(len(classes)):
        pool = np.where(val_y == ci)[0]
        val_sub_idx.extend(rng.choice(pool, size=min(40, len(pool)), replace=False).tolist())
    e_val_sub = e_val[val_sub_idx]
    y_val_sub = val_y[val_sub_idx]
    l14_bal = clf15.decision_function(_l2(np.vstack([e_val_sub, e_adapt_val])))[:, :14]
    y_bal = np.concatenate([y_val_sub, np.full(len(e_adapt_val), h_idx, dtype=np.int64)])
    t_adapt = float(fit_temperature(l14_bal, y_bal)["temperature"])

    # Calibrate reliability thresholds specifically using field adapt_val + PV val (no test/onion leakage!)
    l15_pv = clf15.decision_function(_l2(e_val))
    l15_ad = clf15.decision_function(_l2(e_adapt_val))
    p15_ad = softmax_logits(l15_ad, t_adapt)
    l14_ad = l15_ad[:, :14]
    p14_ad = softmax_logits(l14_ad, t_adapt)
    ent_ad = normalized_entropy(p14_ad)
    eng_ad = compute_energy_score(l14_ad, temperature=t_adapt)
    conf_ad = np.max(p14_ad, axis=1)

    crop_p_val = crop_clf.predict_proba(_l2(np.vstack([e_val, e_adapt_val])))
    crop_supp_max_val = np.max(crop_p_val[:, :2], axis=1)
    crop_min_conf = float(np.quantile(crop_supp_max_val, 0.03))

    max_ent = round(min(0.32, float(np.quantile(ent_ad, 0.95)) + 0.12), 4)
    max_e = round(min(-3.0, float(np.quantile(eng_ad, 0.95)) + 0.70), 4)
    min_c = round(max(0.75, float(np.quantile(conf_ad, 0.05)) - 0.10), 4)
    max_ood_sink_p = round(max(0.15, float(np.quantile(p15_ad[:, 14], 0.97)) + 0.10), 4)

    # Save weights cleanly
    np.savez(
        REPO / "models" / "metadata" / "field_adapter_resnet18.npz",
        coef=clf15.coef_[:14].astype(np.float32),
        intercept=clf15.intercept_[:14].astype(np.float32),
        coef_ood_sink=clf15.coef_[14].astype(np.float32),
        intercept_ood_sink=np.array([clf15.intercept_[14]], dtype=np.float32),
    )
    np.savez(
        REPO / "models" / "metadata" / "crop_gate_resnet18.npz",
        coef=crop_clf.coef_.astype(np.float32),
        intercept=crop_clf.intercept_.astype(np.float32),
    )

    crop_meta = {
        "backbone": "resnet18",
        "method": "Zero-PyTorch 512-d L2 logistic crop gate calibrated on PlantVillage cal + soil composites + single-site field_adapt + bare soil + PV OOD crops (0 onion training images)",
        "classes": crop_names,
        "min_conf": round(crop_min_conf, 4),
        "min_foliar_green_pct": 1.6,
    }

    def _eval_full(emb: np.ndarray, rgbs_list: list[np.ndarray]):
        x = _l2(emb)
        l15 = clf15.decision_function(x)
        p15 = softmax_logits(l15, t_adapt)
        l14 = l15[:, :14]
        p14 = softmax_logits(l14, t_adapt)
        ent = normalized_entropy(p14)
        eng = compute_energy_score(l14, temperature=t_adapt)
        conf = np.max(p14, axis=1)

        cp = crop_clf.predict_proba(x)
        c_top = np.argmax(cp, axis=1)
        c_conf = np.max(cp, axis=1)
        foliar = np.array([estimate_foliar_green_pct(r) for r in rgbs_list])

        crop_pass = (
            (c_top <= 1)
            & (c_conf >= crop_min_conf)
            & (~((foliar < 1.6) & ((c_top == 2) | (foliar < 0.8))))
        )
        gate_pass = (
            (ent <= max_ent)
            & (eng <= max_e)
            & (conf >= min_c)
            & (p15[:, 14] <= max_ood_sink_p)
            & (np.argmax(p15, axis=1) < 14)
        )
        accept = crop_pass & gate_pass
        pred14 = np.argmax(p14, axis=1)
        return accept, crop_pass, c_top, pred14, eng, p14

    acc_pv, cp_pv, ct_pv, pr_pv, en_pv, _ = _eval_full(e_test, test_rgbs)
    acc_ft, cp_ft, ct_ft, pr_ft, en_ft, _ = _eval_full(e_ftest, ftest_rgbs)
    acc_od, cp_od, ct_od, pr_od, en_od, _ = _eval_full(e_ood_ev, ood_ev_rgbs)

    # Crop gate confusion matrix on (PV test + grouped field_test + PV OOD eval)
    y_crop_true = np.concatenate([
        np.array([_pv_to_crop_idx(y) for y in test_y]),
        np.zeros(len(e_ftest), dtype=np.int64),
        np.full(len(e_ood_ev), 3, dtype=np.int64),
    ])
    y_crop_pred = np.concatenate([ct_pv, ct_ft, ct_od])
    cm_crop = confusion_matrix(y_crop_true, y_crop_pred, labels=[0, 1, 2, 3]).tolist()

    crop_meta["eval_no_onion_leakage"] = {
        "crop_classes_labels": crop_names,
        "confusion_matrix_pvtest_fieldtest_pvoood": cm_crop,
        "pv_tomato_grape_wrongly_rejected_rate": round(float(1.0 - np.mean(cp_pv)), 4),
        "field_tomato_wrongly_rejected_rate": round(float(1.0 - np.mean(cp_ft)), 4),
        "unfamiliar_pv_ood_crop_accepted_rate": round(float(np.mean(cp_od)), 4),
    }
    (REPO / "models" / "metadata" / "crop_gate_resnet18.json").write_text(
        json.dumps(crop_meta, indent=2), encoding="utf-8"
    )

    auroc_pv_ood = float(roc_auc_score(np.concatenate([np.zeros(len(en_pv)), np.ones(len(en_od))]), np.concatenate([en_pv, en_od])))
    auroc_ft_ood = float(roc_auc_score(np.concatenate([np.zeros(len(en_ft)), np.ones(len(en_od))]), np.concatenate([en_ft, en_od])))

    adapter_meta = {
        "backbone": "resnet18",
        "method": "Soil-debiased 15-class ONNX 512-d head calibrated on PV cal + fast soil-composites + grouped single-site field_adapt + bare soil + PV OOD crops (0 onion training images)",
        "has_ood_sink_class": True,
        "thresholds": {
            "temperature": round(t_adapt, 4),
            "max_normalized_entropy": max_ent,
            "max_ood_energy": max_e,
            "min_confidence": min_c,
            "max_ood_sink_prob": max_ood_sink_p,
        },
        "benchmarks": {
            "pv_locked_test_acc_before": float(np.mean(np.argmax(softmax_logits(test_log, temp), axis=1) == test_y)),
            "pv_locked_test_acc_after": float(np.mean(pr_pv == test_y)),
            "pv_locked_test_accepted_rate": float(np.mean(acc_pv)),
            "field_heldout_64_grouped_healthy_recall_before": float(np.mean(np.argmax(softmax_logits(ft_log, temp), axis=1) == h_idx)),
            "field_heldout_64_grouped_healthy_recall_after": float(np.mean(pr_ft == h_idx)),
            "field_heldout_64_grouped_reliable_accept_rate": float(np.mean(acc_ft & (pr_ft == h_idx))),
            "unfamiliar_crops_auroc_pv": round(auroc_pv_ood, 4),
            "unfamiliar_crops_auroc_field": round(auroc_ft_ood, 4),
            "unfamiliar_crops_false_accept_rate": round(float(np.mean(acc_od)), 4),
        },
    }
    (REPO / "models" / "metadata" / "field_adapter_resnet18.json").write_text(
        json.dumps(adapter_meta, indent=2), encoding="utf-8"
    )
    print("CROP GATE META:", json.dumps(crop_meta["eval_no_onion_leakage"], indent=2))
    print("ADAPTER BENCHMARKS:", json.dumps(adapter_meta["benchmarks"], indent=2))


if __name__ == "__main__":
    fit_and_save()
