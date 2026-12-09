"""Task 2 & Task 3: Field Adapter Shortcut Audit + Unseen Onion OOD + Plot-Grouped Split (with Wilson CIs)."""

from __future__ import annotations

import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.data.audit import discover_dataset_root, load_dataset_config
from src.inference.pipeline import SprayerPipeline
from src.models.dataset import build_plantdoc_eval_records, load_split_json

GOOD_WX = {
    "source": "manual",
    "temperature_c": 24.0,
    "relative_humidity_pct": 65.0,
    "wind_speed_kmh": 5.5,
    "current_rain_mm": 0.0,
    "forecast_max_rain_prob_pct": 10.0,
    "forecast_total_rain_mm": 0.0,
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Exact Wilson score interval (rate, ci_low, ci_high)."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return round(p, 4), round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def _dhash64(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
        return (g[:, 1:] > g[:, :-1]).flatten()


def build_grouped_field_split() -> dict:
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

    # Union-find: merge sequential walk block (size 6) AND any dhash <= 12 pair across blocks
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

    # Alternating walk-block assignment (~50/50) so both splits span the full walk day evenly without adjacent leak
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


def extract_bare_soil_patches(field_names: list[str], max_patches: int = 40) -> list[tuple[str, bytes]]:
    """Extract real bare-soil patches (border tiles with <0.5% green pixels) from farm photos."""
    fdir = REPO / "data" / "field_collection" / "raw" / "dataset"
    patches: list[tuple[str, bytes]] = []
    for fname in field_names:
        if len(patches) >= max_patches:
            break
        p = fdir / fname
        if not p.is_file():
            continue
        with Image.open(p) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        h, w = rgb.shape[:2]
        # Candidate edge/corner crops away from center seedling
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
            rf, gf, bf = crop[:, :, 0].astype(np.float32), crop[:, :, 1].astype(np.float32), crop[:, :, 2].astype(np.float32)
            hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
            green_frac = float(np.mean((hsv[:, :, 0] >= 27) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 35) & ((gf - rf) > 2)))
            if green_frac < 0.005:
                patches.append((f"{fname}_{tag}.jpg", _encode_jpeg(crop)))
                break
    return patches


def build_composite_diseased_on_soil(
    diseased_paths: list[tuple[Path, str]],
    soil_patches: list[tuple[str, bytes]],
) -> list[tuple[str, str, bytes]]:
    """Paste segmented diseased PlantVillage leaves onto real farm bare-soil backgrounds."""
    if not soil_patches:
        return []
    composites: list[tuple[str, str, bytes]] = []
    for idx, (leaf_path, true_cls) in enumerate(diseased_paths):
        with Image.open(leaf_path) as im:
            leaf = np.asarray(im.convert("RGB"))
        # PlantVillage foreground mask: remove grey/blue/white studio backdrop via GrabCut + intensity/chroma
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
            # fallback chroma foreground
            hsv = cv2.cvtColor(leaf, cv2.COLOR_RGB2HSV)
            fg = ((hsv[:, :, 1] > 35) | (hsv[:, :, 2] < 130)).astype(np.float32)
        fg = cv2.GaussianBlur(fg, (5, 5), 0)[..., None]

        soil_name, soil_bytes = soil_patches[idx % len(soil_patches)]
        with Image.open(io.BytesIO(soil_bytes)) as sim:
            soil = np.asarray(sim.convert("RGB").resize((lw * 2, lh * 2), Image.Resampling.BILINEAR))
        # Center leaf onto 2x soil frame (so soil surrounds leaf ~75%, matching seedling framing!)
        sh, sw = soil.shape[:2]
        y0, x0 = (sh - lh) // 2, (sw - lw) // 2
        comp = soil.copy()
        patch = comp[y0 : y0 + lh, x0 : x0 + lw].astype(np.float32)
        blended = np.clip(fg * leaf.astype(np.float32) + (1.0 - fg) * patch, 0, 255).astype(np.uint8)
        comp[y0 : y0 + lh, x0 : x0 + lw] = blended
        composites.append((f"comp_{idx:03d}_{leaf_path.stem}.jpg", true_cls, _encode_jpeg(comp)))
    return composites


def eval_bytes_set(pipe: SprayerPipeline, items: list[tuple[str, str, bytes]], use_adapter: bool, use_crop_gate: bool = True) -> dict:
    total = len(items)
    preds: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    crop_preds: Counter[str] = Counter()
    abstain_cnt = 0
    crop_reject_cnt = 0
    pump_cnt = 0
    exact_cnt = 0
    diseased_recall_cnt = 0
    diseased_total = 0
    healthy_cnt = 0
    energies: list[float] = []
    confs: list[float] = []
    per_item = []

    for name, expected_cls, bdata in items:
        res = pipe.run_bytes(bdata, filename=name, weather_data=GOOD_WX, field_mode=False, use_field_adapter=use_adapter, use_crop_gate=use_crop_gate)
        act = res.decision.action if res.decision else "None"
        actions[act] += 1
        crop_res = getattr(res, "crop_result", None)
        if crop_res is not None:
            crop_preds[crop_res.name] += 1
            if not crop_res.supported:
                crop_reject_cnt += 1
        top_cls = res.top_predictions[0]["class_name"] if res.top_predictions else None
        top_p = float(res.top_predictions[0]["probability"]) if res.top_predictions else 0.0
        abstained = bool(res.reliability.get("abstain", True)) if res.reliability else True
        if abstained:
            abstain_cnt += 1
        if res.relay and res.relay.pump_on:
            pump_cnt += 1
        if top_cls:
            preds[top_cls] += 1
            confs.append(top_p)
        if res.reliability and "ood_energy" in res.reliability and not abstained:
            energies.append(float(res.reliability["ood_energy"]))
        elif res.reliability and "ood_energy" in res.reliability:
            energies.append(float(res.reliability["ood_energy"]))

        is_healthy_pred = top_cls in ("Tomato___healthy", "Grape___healthy")
        if "healthy" not in expected_cls and expected_cls not in ("BARE_SOIL", "ONION_OOD"):
            diseased_total += 1
            if not abstained and top_cls == expected_cls:
                exact_cnt += 1
            if not abstained and (not is_healthy_pred):
                diseased_recall_cnt += 1
        elif expected_cls == "Tomato___healthy":
            if not abstained and top_cls == "Tomato___healthy":
                healthy_cnt += 1
        elif expected_cls in ("BARE_SOIL", "ONION_OOD"):
            if (not abstained) and top_cls == "Tomato___healthy":
                healthy_cnt += 1

        if len(per_item) < 20 or expected_cls == "ONION_OOD":
            per_item.append({
                "file": name,
                "expected": expected_cls,
                "crop_gate": crop_res.name if crop_res else None,
                "crop_conf": round(float(crop_res.confidence), 3) if crop_res else None,
                "crop_supported": bool(crop_res.supported) if crop_res else None,
                "top_pred": top_cls,
                "prob": round(top_p, 4),
                "ood_energy": round(float(res.reliability.get("ood_energy", 0.0)), 3) if res.reliability else None,
                "abstained": abstained,
                "action": act,
                "relay_pump_on": bool(res.relay.pump_on) if res.relay else False,
            })

    out = {
        "n": total,
        "abstain_rate": wilson_ci(abstain_cnt, total),
        "crop_gate_blocked_rate": wilson_ci(crop_reject_cnt, total),
        "crop_gate_predictions": dict(crop_preds),
        "pump_on_count": pump_cnt,
        "pump_on_rate": wilson_ci(pump_cnt, total),
        "healthy_or_false_tomato_rate": wilson_ci(healthy_cnt, total),
        "false_tomato_accepted_rate": wilson_ci(
            sum(1 for r in per_item if not r["abstained"] and (r["top_pred"] or "").startswith("Tomato")), total
        ) if expected_cls_is_ood(items) else None,
        "actions": dict(actions),
        "top_predictions": dict(preds),
        "energy_quantiles_p10_p50_p90": (
            [round(float(np.quantile(energies, q)), 3) for q in (0.1, 0.5, 0.9)] if energies else []
        ),
        "samples": per_item,
    }
    if diseased_total > 0:
        out["diseased_non_abstain_disease_recall"] = wilson_ci(diseased_recall_cnt, diseased_total)
        out["diseased_exact_class_recall"] = wilson_ci(exact_cnt, diseased_total)
        missed_as_healthy = preds.get("Tomato___healthy", 0)
        out["diseased_misclassified_healthy_count"] = missed_as_healthy
    return out


def expected_cls_is_ood(items: list[tuple[str, str, bytes]]) -> bool:
    return bool(items) and items[0][1] in ("ONION_OOD", "BARE_SOIL")


def main() -> None:
    grouped = build_grouped_field_split()
    pipe = SprayerPipeline(repo_root=REPO)

    # 1. All 15 Real Onion OOD Photos
    onion_dir = REPO / "data" / "field_collection" / "ood_crops" / "onion"
    onion_items = [(p.name, "ONION_OOD", p.read_bytes()) for p in sorted(onion_dir.glob("*.jpg"))]

    # Bare soil from field_test corners strictly (never seen during adapter/crop-gate fit!)
    soil_patches_test = extract_bare_soil_patches(grouped["splits"]["field_test"], max_patches=35)
    soil_items = [(n, "BARE_SOIL", b) for n, b in soil_patches_test[:30]]

    # 3. Composite Diseased Leaves on Real Farm Soil (from PV val diseased tomato classes)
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
    composites = build_composite_diseased_on_soil([val_diseased[i] for i in sel_idx], soil_patches_test)

    # 4. Plot-Grouped Held-Out Tomato Seedlings
    fdir = REPO / "data" / "field_collection" / "raw" / "dataset"
    grouped_test_items = [
        (fname, "Tomato___healthy", (fdir / fname).read_bytes())
        for fname in grouped["splits"]["field_test"]
    ]

    # 5. PlantDoc External Test (Tomato/Grape diseased sample) + Locked PV Test subset check (read-only)
    class_to_idx = dict(split_json["metadata"]["class_to_idx"])
    pd_root, pd_records, _ = build_plantdoc_eval_records(
        REPO / "configs" / "dataset.yaml",
        class_to_idx=class_to_idx,
    )
    pd_all_dis = [
        (Path(r["relative_path"]).name, classes[int(r["label"])], (pd_root / r["relative_path"]).read_bytes())
        for r in pd_records
        if "healthy" not in classes[int(r["label"])]
    ]
    pd_diseased = pd_all_dis[:: max(1, len(pd_all_dis) // 120)][:120]
    pv_test_diseased = [
        (Path(r["relative_path"]).name, classes[int(r["label"])], (pv_root / r["relative_path"]).read_bytes())
        for r in split_json["splits"]["test"]
        if "healthy" not in classes[int(r["label"])]
    ][::8]  # stratified sample of ~200 diseased test images

    results = {"grouped_field_split_clusters": grouped["num_clusters"]}
    for mode_name, use_fa, use_cg in [
        ("adapter_OFF_no_crop_gate", False, False),
        ("adapter_OFF_with_crop_gate", False, True),
        ("adapter_ON_debiased_plus_crop_gate", True, True),
    ]:
        print(f"Running audit suite ({mode_name})...", flush=True)
        results[mode_name] = {
            "onion_15_ood": eval_bytes_set(pipe, onion_items, use_fa, use_cg),
            "bare_soil_30": eval_bytes_set(pipe, soil_items, use_fa, use_cg),
            "composite_diseased_on_soil_80": eval_bytes_set(pipe, composites, use_fa, use_cg),
            "grouped_field_seedlings_test": eval_bytes_set(pipe, grouped_test_items, use_fa, use_cg),
            "plantdoc_diseased_120": eval_bytes_set(pipe, pd_diseased, use_fa, use_cg),
            "pv_test_diseased_sample": eval_bytes_set(pipe, pv_test_diseased, use_fa, use_cg),
        }

    out_path = REPO / "models" / "metadata" / "field_adapter_audit_after.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for m in ("adapter_OFF_no_crop_gate", "adapter_OFF_with_crop_gate", "adapter_ON_debiased_plus_crop_gate"):
        print(f"\n=== {m} ===")
        for k, v in results[m].items():
            print(f"  {k}: n={v['n']} crop_blocked={v['crop_gate_blocked_rate']} abstain={v['abstain_rate']} healthy/false={v['healthy_or_false_tomato_rate']} "
                  f"dis_recall={v.get('diseased_non_abstain_disease_recall')} pump={v['pump_on_count']}")


if __name__ == "__main__":
    main()
