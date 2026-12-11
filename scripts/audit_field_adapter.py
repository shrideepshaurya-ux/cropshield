"""Task 2 & Task 3: Zero-Leakage Field Adapter Audit, Full 4-Config PV/PlantDoc Matrix & Onion OOD."""

from __future__ import annotations

import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.data.audit import discover_dataset_root, load_dataset_config
from src.decision.policy import ACTION_INTERVENE
from src.inference.pipeline import SprayerPipeline
from src.models.dataset import build_plantdoc_eval_records, load_split_json
from src.ood.detector import check_reliability_gate

GOOD_WX = {
    "source": "manual",
    "temperature_c": 24.0,
    "relative_humidity_pct": 65.0,
    "wind_speed_kmh": 5.5,
    "current_rain_mm": 0.0,
    "forecast_max_rain_prob_pct": 10.0,
    "forecast_total_rain_mm": 0.0,
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Exact Wilson score interval [rate, ci_low, ci_high]."""
    if total <= 0:
        return [0.0, 0.0, 0.0]
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(p, 4), round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def _dhash64(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
        return (g[:, 1:] > g[:, :-1]).flatten()


def build_grouped_field_split() -> dict[str, Any]:
    """Group 130 seedlings by walk-order blocks (6 consecutive frames/plot) + dhash<=12."""
    fdir = REPO / "data" / "field_collection" / "raw" / "dataset"
    early_names = {
        "img 3.jpeg", "img1.jpeg", "img10.jpeg", "img11.jpeg", "img12.jpeg", "img13.jpeg",
        "img2.jpeg", "img4.jpeg", "img5.jpeg", "img7.jpeg", "img8.jpeg", "img9.jpeg", "\u202bimg6.jpeg",
    }
    f130 = sorted(
        (p for p in fdir.iterdir() if p.is_file() and p.name not in early_names),
        key=lambda p: int("".join(c for c in p.name if c.isdigit()) or 0),
    )
    hmap = {p.name: _dhash64(p) for p in f130}
    names = [p.name for p in f130]

    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(0, len(names), 6):
        block = names[i : i + 6]
        for b in block[1:]:
            union(block[0], b)
    for i, n1 in enumerate(names):
        for n2 in names[i + 1 :]:
            if int(np.sum(hmap[n1] != hmap[n2])) <= 12:
                union(n1, n2)

    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    group_list = sorted(groups.values(), key=lambda g: names.index(g[0]))

    adapt_grp, test_grp = [], []
    for idx, g in enumerate(group_list):
        if idx % 2 == 0:
            adapt_grp.extend(g)
        else:
            test_grp.extend(g)

    manifest = {
        "method": "Contiguous 6-image plot-walk blocks merged with 64-bit dhash<=12 connected components",
        "num_clusters": len(group_list),
        "cluster_sizes": [len(g) for g in group_list],
        "splits": {
            "field_adapt": adapt_grp,
            "field_test": test_grp,
            "early_nursery_eval": sorted(early_names),
        },
    }
    (REPO / "data" / "field_collection" / "field_grouped_split.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _encode_jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def extract_bare_soil_patches(
    source_paths: list[Path],
    max_patches: int = 40,
) -> list[tuple[str, str, bytes]]:
    """Extract real bare-soil border corners (<0.5% green pixels); returns (patch_name, source_file, jpeg_bytes)."""
    patches: list[tuple[str, str, bytes]] = []
    for p in source_paths:
        if len(patches) >= max_patches:
            break
        if not p.is_file():
            continue
        with Image.open(p) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        h, w = rgb.shape[:2]
        tile = min(h, w) // 3
        if tile < 160:
            continue
        candidates = [
            ("tl", rgb[:tile, :tile]),
            ("tr", rgb[:tile, w - tile :]),
            ("bl", rgb[h - tile :, :tile]),
            ("br", rgb[h - tile :, w - tile :]),
        ]
        for tag, crop in candidates:
            rf, gf = crop[:, :, 0].astype(np.float32), crop[:, :, 1].astype(np.float32)
            hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
            green_frac = float(
                np.mean((hsv[:, :, 0] >= 27) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 35) & ((gf - rf) > 2))
            )
            if green_frac < 0.005:
                patches.append((f"{p.stem}_{tag}.jpg", p.name, _encode_jpeg(crop)))
                break
    return patches


def build_composite_diseased_on_soil(
    diseased_paths: list[tuple[Path, str]],
    soil_patches: list[tuple[str, str, bytes]],
) -> list[tuple[str, str, bytes]]:
    """Paste segmented diseased PlantVillage leaves onto held-out farm bare-soil backgrounds."""
    if not soil_patches:
        return []
    composites: list[tuple[str, str, bytes]] = []
    for idx, (leaf_path, true_cls) in enumerate(diseased_paths):
        with Image.open(leaf_path) as im:
            leaf = np.asarray(im.convert("RGB"))
        lh, lw = leaf.shape[:2]
        bgd_mask = np.zeros((lh, lw), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (8, 8, max(10, lw - 16), max(10, lh - 16))
        try:
            cv2.grabCut(leaf, bgd_mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
            fg = ((bgd_mask == cv2.GC_FGD) | (bgd_mask == cv2.GC_PR_FGD)).astype(np.float32)
        except Exception:
            fg = np.ones((lh, lw), dtype=np.float32)
        if float(np.mean(fg)) < 0.15 or float(np.mean(fg)) > 0.92:
            hsv = cv2.cvtColor(leaf, cv2.COLOR_RGB2HSV)
            fg = ((hsv[:, :, 1] > 35) | (hsv[:, :, 2] < 130)).astype(np.float32)
        fg = cv2.GaussianBlur(fg, (5, 5), 0)[..., None]

        _, _, soil_bytes = soil_patches[idx % len(soil_patches)]
        with Image.open(io.BytesIO(soil_bytes)) as sim:
            soil = np.asarray(sim.convert("RGB").resize((lw * 2, lh * 2), Image.Resampling.BILINEAR))
        sh, sw = soil.shape[:2]
        y0, x0 = (sh - lh) // 2, (sw - lw) // 2
        comp = soil.copy()
        patch = comp[y0 : y0 + lh, x0 : x0 + lw].astype(np.float32)
        comp[y0 : y0 + lh, x0 : x0 + lw] = np.clip(
            fg * leaf.astype(np.float32) + (1.0 - fg) * patch, 0, 255
        ).astype(np.uint8)
        composites.append((f"comp_{idx:03d}_{leaf_path.stem}.jpg", true_cls, _encode_jpeg(comp)))
    return composites


def _load_rgb_path(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


def _load_rgb_bytes(b: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(b)) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


def extract_cached_forwards(
    pipe: SprayerPipeline,
    items_iter: list[tuple[str, str, Path | bytes]],
    label: str = "",
) -> list[dict[str, Any]]:
    """Stream ONNX forward + Crop Gate once per image (zero bulk RGB RAM accumulation)."""
    pred = pipe.predictor
    cg = pipe.crop_gate
    cached: list[dict[str, Any]] = []
    for name, expected_cls, src in items_iter:
        rgb = _load_rgb_path(src) if isinstance(src, Path) else _load_rgb_bytes(src)
        raw_logits, _, fmap = pred.predict_logits_with_cam(rgb)
        crop_res = cg.identify(rgb, feat_map=fmap)
        ad_logits = pred.adapt_logits_from_feat_map(fmap) if fmap is not None and pred.has_field_adapter else None
        sink_log = pred.adapt_ood_sink_logit(fmap) if fmap is not None else None
        cached.append({
            "name": name,
            "expected": expected_cls,
            "raw_logits": raw_logits,
            "ad_logits": ad_logits,
            "sink_log": sink_log,
            "crop_res": crop_res,
        })
    if label:
        print(f"  Cached {label}: n={len(cached)}", flush=True)
    return cached


def eval_cached_config(
    pipe: SprayerPipeline,
    cached: list[dict[str, Any]],
    use_adapter: bool,
    use_crop_gate: bool,
    store_all_samples: bool = False,
) -> dict[str, Any]:
    """Evaluate exact SprayerPipeline reliability + crop-gate semantics across any dataset."""
    classes = pipe.predictor.classes
    gate_cfg = pipe.cal_cfg["reliability_gate"]
    a_thr = getattr(pipe.predictor, "_field_adapter_thresholds", None) or {}
    total = len(cached)

    preds_gated: Counter[str] = Counter()
    preds_raw: Counter[str] = Counter()
    crop_preds: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()

    abstain_cnt = crop_reject_cnt = cg_reject_tom = cg_reject_grape = 0
    n_tom = n_grape = 0
    exact_gated_cnt = exact_raw_cnt = 0
    dis_total = dis_raw_recall_cnt = dis_gated_recall_cnt = 0
    dis_raw_missed_hl = dis_gated_missed_hl = 0
    hl_total = hl_raw_recall_cnt = hl_gated_recall_cnt = 0
    false_tomato_accepted_cnt = false_healthy_accepted_cnt = 0
    energies: list[float] = []
    sink_probs: list[float] = []
    samples: list[dict[str, Any]] = []

    for row in cached:
        name = row["name"]
        expected_cls = row["expected"]
        cr = row["crop_res"]
        crop_preds[cr.name] += 1

        is_tom = expected_cls.startswith("Tomato___")
        is_grp = expected_cls.startswith("Grape___")
        if is_tom:
            n_tom += 1
        elif is_grp:
            n_grape += 1

        cg_blocked = use_crop_gate and (not cr.supported)
        if cg_blocked:
            crop_reject_cnt += 1
            if is_tom:
                cg_reject_tom += 1
            elif is_grp:
                cg_reject_grape += 1

        if use_adapter and row["ad_logits"] is not None:
            logits = row["ad_logits"]
            a_temp = float(a_thr.get("temperature", 1.0))
            rel = check_reliability_gate(
                logits_1d=logits,
                temperature=a_temp,
                max_normalized_entropy=float(a_thr.get("max_normalized_entropy", 0.28)),
                min_confidence=float(a_thr.get("min_confidence", 0.80)),
                max_ood_energy=float(a_thr.get("max_ood_energy", -4.8)),
            )
            if row["sink_log"] is not None:
                l15 = np.append(logits, row["sink_log"]) / max(a_temp, 1e-6)
                l15_s = l15 - np.max(l15)
                p15 = np.exp(l15_s) / np.sum(np.exp(l15_s))
                sink_p = float(p15[-1])
                sink_probs.append(sink_p)
                max_s = float(a_thr.get("max_ood_sink_prob", 0.20))
                if sink_p > max_s or int(np.argmax(p15)) == len(l15) - 1:
                    rel["reliable"] = False
                    rel["abstain"] = True
                    rel["message"] = f"Debiased adapter OOD/soil sink triggered ({sink_p:.2f} > {max_s:.2f})"
        else:
            logits = row["raw_logits"]
            rel = check_reliability_gate(
                logits_1d=logits,
                temperature=pipe.predictor.temperature,
                max_normalized_entropy=float(gate_cfg.get("max_normalized_entropy", 0.45)),
                min_confidence=float(gate_cfg.get("min_confidence", 0.55)),
                max_ood_energy=float(gate_cfg.get("max_ood_energy", -3.0)),
            )

        energies.append(float(rel["ood_energy"]))
        probs = rel["probs"]
        top_idx = int(np.argmax(probs))
        top_cls = classes[top_idx]
        top_p = float(probs[top_idx])
        preds_raw[top_cls] += 1

        rel_abstained = bool(rel["abstain"])
        abstained = cg_blocked or rel_abstained
        if abstained:
            abstain_cnt += 1
            if cg_blocked:
                reason_counts[f"crop_gate_{cr.name}"] += 1
            elif "sink triggered" in rel.get("message", ""):
                reason_counts[f"sink_gate_{top_cls}"] += 1
            else:
                reason_counts[f"rel_gate_{top_cls}"] += 1
        else:
            preds_gated[top_cls] += 1
            reason_counts[f"accepted_{top_cls}"] += 1

        if top_cls == expected_cls:
            exact_raw_cnt += 1
            if not abstained:
                exact_gated_cnt += 1

        is_healthy_pred = top_cls in ("Tomato___healthy", "Grape___healthy")
        if expected_cls in ("BARE_SOIL", "ONION_OOD"):
            if not abstained and top_cls.startswith("Tomato"):
                false_tomato_accepted_cnt += 1
            if not abstained and top_cls == "Tomato___healthy":
                false_healthy_accepted_cnt += 1
        elif "healthy" in expected_cls:
            hl_total += 1
            if is_healthy_pred:
                hl_raw_recall_cnt += 1
                if not abstained:
                    hl_gated_recall_cnt += 1
        else:
            dis_total += 1
            if not is_healthy_pred:
                dis_raw_recall_cnt += 1
                if not abstained:
                    dis_gated_recall_cnt += 1
            else:
                dis_raw_missed_hl += 1
                if not abstained:
                    dis_gated_missed_hl += 1

        if store_all_samples or len(samples) < 20:
            samples.append({
                "file": name,
                "expected": expected_cls,
                "crop_gate": cr.name,
                "crop_conf": round(float(cr.confidence), 3),
                "crop_probs": cr.probabilities,
                "crop_supported": bool(cr.supported) if use_crop_gate else True,
                "raw_top_pred": top_cls,
                "raw_prob": round(top_p, 4),
                "ood_energy": round(float(rel["ood_energy"]), 3),
                "norm_entropy": round(float(rel["normalized_entropy"]), 3),
                "abstained": abstained,
                "accepted_pred": None if abstained else top_cls,
            })

    out: dict[str, Any] = {
        "n": total,
        "abstain_or_reject_rate": wilson_ci(abstain_cnt, total),
        "crop_gate_false_or_target_reject_rate": wilson_ci(crop_reject_cnt, total),
        "crop_gate_predictions": dict(crop_preds),
        "reason_breakdown": dict(reason_counts),
        "raw_exact_acc": wilson_ci(exact_raw_cnt, total),
        "gated_exact_acc": wilson_ci(exact_gated_cnt, total),
        "raw_top_predictions": dict(preds_raw),
        "gated_accepted_predictions": dict(preds_gated),
        "energy_quantiles_p10_p50_p90": (
            [round(float(np.quantile(energies, q)), 3) for q in (0.1, 0.5, 0.9)] if energies else []
        ),
        "sink_prob_quantiles_p50_p90": (
            [round(float(np.quantile(sink_probs, q)), 3) for q in (0.5, 0.9)] if sink_probs else []
        ),
        "samples": samples,
    }
    if n_tom > 0:
        out["crop_gate_false_reject_tomato"] = wilson_ci(cg_reject_tom, n_tom)
    if n_grape > 0:
        out["crop_gate_false_reject_grape"] = wilson_ci(cg_reject_grape, n_grape)
    if expected_cls_is_ood_or_soil(cached):
        out["false_tomato_accepted_rate"] = wilson_ci(false_tomato_accepted_cnt, total)
        out["healthy_or_false_tomato_rate"] = wilson_ci(false_healthy_accepted_cnt, total)
    if hl_total > 0:
        out["healthy_raw_recall"] = wilson_ci(hl_raw_recall_cnt, hl_total)
        out["healthy_or_false_tomato_rate"] = wilson_ci(hl_gated_recall_cnt, hl_total)
    if dis_total > 0:
        out["diseased_n"] = dis_total
        out["diseased_raw_nonhealthy_recall"] = wilson_ci(dis_raw_recall_cnt, dis_total)
        out["diseased_non_abstain_disease_recall"] = wilson_ci(dis_gated_recall_cnt, dis_total)
        out["diseased_raw_missed_as_healthy_rate"] = wilson_ci(dis_raw_missed_hl, dis_total)
        out["diseased_gated_missed_as_healthy_rate"] = wilson_ci(dis_gated_missed_hl, dis_total)
        out["diseased_raw_missed_healthy_count"] = dis_raw_missed_hl
        out["diseased_misclassified_healthy_count"] = dis_gated_missed_hl
    return out


def expected_cls_is_ood_or_soil(cached: list[dict[str, Any]]) -> bool:
    return bool(cached) and cached[0]["expected"] in ("ONION_OOD", "BARE_SOIL")


def verify_e2e_relay_and_pipeline(
    pipe: SprayerPipeline, items: list[tuple[str, str, bytes]], use_adapter: bool, use_crop_gate: bool
) -> dict[str, Any]:
    """Run full SprayerPipeline.run_bytes (including quality gate & relay) on onion/soil/seedling sets."""
    pump_cnt = 0
    actions: Counter[str] = Counter()
    for name, _, bdata in items:
        res = pipe.run_bytes(
            bdata, filename=name, weather_data=GOOD_WX, field_mode=False,
            use_field_adapter=use_adapter, use_crop_gate=use_crop_gate,
        )
        actions[res.decision.action if res.decision else "None"] += 1
        if res.relay and res.relay.pump_on:
            pump_cnt += 1
    return {"pump_on_count": pump_cnt, "pump_on_rate": wilson_ci(pump_cnt, len(items)), "actions": dict(actions)}


def main() -> None:
    grouped = build_grouped_field_split()
    pipe = SprayerPipeline(repo_root=REPO)
    fdir = REPO / "data" / "field_collection" / "raw" / "dataset"

    # Explicit zero-leakage assertion on fit vs eval soil sources
    adapt_all = list(grouped["splits"]["field_adapt"])
    n_adapt_tr = max(30, int(round(0.70 * len(adapt_all))))
    adapt_tr_sources = set(adapt_all[:n_adapt_tr])
    ftest_names = list(grouped["splits"]["field_test"])
    assert adapt_tr_sources.isdisjoint(set(ftest_names)), "LEAKAGE: adapt_tr and field_test must be disjoint!"

    # 1. Real Onion OOD (n=15)
    onion_dir = REPO / "data" / "field_collection" / "ood_crops" / "onion"
    onion_paths = sorted(onion_dir.glob("*.jpg"))
    onion_bytes = [(p.name, "ONION_OOD", p.read_bytes()) for p in onion_paths]

    # 2A. Held-out field_test bare soil (n=30) + provenance check
    soil_patches_test = extract_bare_soil_patches([fdir / fn for fn in ftest_names], max_patches=35)[:30]
    eval_soil_sources = {src for _, src, _ in soil_patches_test}
    assert adapt_tr_sources.isdisjoint(eval_soil_sources), "LEAKAGE: bare-soil eval patches must not come from fit images!"
    soil_test_bytes = [(n, "BARE_SOIL", b) for n, _, b in soil_patches_test]

    # 2B. Completely separate onion-plot bare-soil corners (zero onion images used in any fitting)
    soil_patches_onion = extract_bare_soil_patches(onion_paths, max_patches=15)
    soil_onion_bytes = [(n, "BARE_SOIL", b) for n, _, b in soil_patches_onion]

    # 3. Composited Diseased PV Leaves onto held-out soil corners (n=80)
    ds_cfg = load_dataset_config(REPO / "configs" / "dataset.yaml")
    pv_root, _ = discover_dataset_root(
        REPO, ds_cfg["datasets"]["plantvillage"]["root"], ds_cfg["datasets"]["plantvillage"]["preferred_subdirs"]
    )
    split_json = load_split_json(REPO / "data" / "splits" / "split.json")
    classes = split_json["metadata"]["classes"]
    val_diseased = [
        (pv_root / r["relative_path"], classes[int(r["label"])])
        for r in split_json["splits"]["val"]
        if classes[int(r["label"])].startswith("Tomato___") and "healthy" not in classes[int(r["label"])]
    ]
    rng = np.random.default_rng(42)
    sel_idx = rng.choice(len(val_diseased), size=min(80, len(val_diseased)), replace=False)
    comp_bytes = build_composite_diseased_on_soil([val_diseased[i] for i in sel_idx], soil_patches_test)

    # 4. Plot-grouped held-out healthy tomato seedlings (n=64)
    seed_bytes = [(fn, "Tomato___healthy", (fdir / fn).read_bytes()) for fn in ftest_names]

    # 5. Full Locked PlantVillage ONNX Test (ALL 2,224 images — streamed by Path)
    pv_test_refs = [
        (Path(r["relative_path"]).name, classes[int(r["label"])], pv_root / r["relative_path"])
        for r in split_json["splits"]["test"]
    ]

    # 6. Full PlantDoc Field-Style Dataset (ALL 879: 746 Tomato + 133 Grape — streamed by Path)
    c2i = dict(split_json["metadata"]["class_to_idx"])
    pd_root, pd_recs, _ = build_plantdoc_eval_records(REPO / "configs" / "dataset.yaml", class_to_idx=c2i)
    pd_full_refs = [
        (Path(r["relative_path"]).name, classes[int(r["label"])], pd_root / r["relative_path"])
        for r in pd_recs
    ]

    print("Caching ONNX forwards once per dataset (streaming)...", flush=True)
    caches = {
        "onion_15_ood": (extract_cached_forwards(pipe, onion_bytes, "onion_15_ood"), True, onion_bytes),
        "bare_soil_30": (extract_cached_forwards(pipe, soil_test_bytes, "bare_soil_30"), False, soil_test_bytes),
        "bare_soil_disjoint_onion_plot": (extract_cached_forwards(pipe, soil_onion_bytes, "bare_soil_onion"), False, soil_onion_bytes),
        "composite_diseased_on_soil_80": (extract_cached_forwards(pipe, comp_bytes, "composite_80"), False, comp_bytes),
        "grouped_field_seedlings_test": (extract_cached_forwards(pipe, seed_bytes, "seedlings_64"), False, seed_bytes),
        "pv_locked_test_full_2224": (extract_cached_forwards(pipe, pv_test_refs, "pv_full_2224"), False, None),
        "plantdoc_full_879": (extract_cached_forwards(pipe, pd_full_refs, "plantdoc_full_879"), False, None),
    }

    configs = [
        ("Config_A_base_ONNX_OFF_OFF", False, False),
        ("Config_B_base_ONNX_CropGate_ON", False, True),
        ("Config_C_debiased_Adapter_ON_NoCropGate", True, False),
        ("Config_D_full_debiased_Adapter_Plus_CropGate", True, True),
    ]

    results: dict[str, Any] = {
        "grouped_field_split_clusters": grouped["num_clusters"],
        "soil_leakage_audit": {
            "fit_soil_source_count": len(adapt_tr_sources),
            "fit_soil_sources": sorted(adapt_tr_sources),
            "eval_field_test_soil_sources": sorted(eval_soil_sources),
            "eval_disjoint_onion_soil_sources": sorted({src for _, src, _ in soil_patches_onion}),
            "fit_eval_filename_overlap_count": len(adapt_tr_sources & eval_soil_sources),
            "same_site_caveat": (
                "bare_soil_30 patches are cropped strictly from held-out field_test photos (0 image/cluster overlap with adapt_tr), "
                "though captured at the same farm site; bare_soil_disjoint_onion_plot comes from untouched onion-plot frames."
            ),
        },
        "config_definitions": {
            "Config_A_base_ONNX_OFF_OFF": "Lab ResNet18 ONNX base + temp OOD gate; Field Adapter OFF, Crop Gate OFF",
            "Config_B_base_ONNX_CropGate_ON": "Lab ResNet18 ONNX base + temp OOD gate + Crop Gate ON; Field Adapter OFF",
            "Config_C_debiased_Adapter_ON_NoCropGate": "Soil-Debiased 15-class Field Adapter ON + sink/OOD gate; Crop Gate OFF",
            "Config_D_full_debiased_Adapter_Plus_CropGate": "Full Guarded Pipeline: Soil-Debiased 15-class Field Adapter ON + Crop Gate ON",
        },
    }

    for cfg_name, use_fa, use_cg in configs:
        print(f"Evaluating {cfg_name}...", flush=True)
        cfg_block: dict[str, Any] = {}
        for ds_name, (cached, all_samp, raw_bytes_list) in caches.items():
            metrics = eval_cached_config(pipe, cached, use_fa, use_cg, store_all_samples=all_samp)
            if raw_bytes_list is not None:
                metrics.update(verify_e2e_relay_and_pipeline(pipe, raw_bytes_list, use_fa, use_cg))
            cfg_block[ds_name] = metrics
        results[cfg_name] = cfg_block

    out_path = REPO / "models" / "metadata" / "field_adapter_audit_after.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved full 4-config zero-leakage audit to", out_path)


if __name__ == "__main__":
    main()
