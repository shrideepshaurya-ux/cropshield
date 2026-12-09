"""Fit Split Conformal Prediction (calibration -> test) and benchmark PlantDoc field modes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration.conformal import evaluate_conformal_sets, fit_split_conformal
from src.calibration.temperature_scaling import softmax_logits
from src.data.audit import discover_dataset_root, load_dataset_config
from src.inference.pipeline import preprocess_rgb_for_imagenet
from src.models.dataset import build_plantdoc_eval_records, load_split_json
from src.severity.field_preprocess import build_tta_views, isolate_leaf_foreground


def _batched_onnx_logits(
    session: ort.InferenceSession,
    tensors: list[np.ndarray],
    batch_size: int = 32,
) -> np.ndarray:
    in_name = session.get_inputs()[0].name
    chunks: list[np.ndarray] = []
    for i in range(0, len(tensors), batch_size):
        batch = np.concatenate(tensors[i : i + batch_size], axis=0)
        out = session.run(None, {in_name: batch})[0]
        chunks.append(np.asarray(out, dtype=np.float64))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0))


def _load_split_tensors(pv_root: Path, records: list[dict[str, Any]]) -> tuple[list[np.ndarray], np.ndarray]:
    tensors: list[np.ndarray] = []
    labels: list[int] = []
    for rec in records:
        p = pv_root / rec["relative_path"]
        if not p.is_file():
            continue
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        tensors.append(preprocess_rgb_for_imagenet(rgb, image_size=224))
        labels.append(int(rec["label"]))
    return tensors, np.asarray(labels, dtype=np.int64)


def run_conformal_calibration_and_eval(force_conformal: bool = False) -> dict[str, Any]:
    ds_cfg = load_dataset_config(REPO_ROOT / "configs" / "dataset.yaml")
    pv_cfg = ds_cfg["datasets"]["plantvillage"]
    pv_root, _ = discover_dataset_root(
        REPO_ROOT,
        pv_cfg.get("root"),
        preferred_subdirs=pv_cfg.get("preferred_subdirs"),
    )
    if pv_root is None:
        raise FileNotFoundError("Could not locate PlantVillage image root.")
    split_json = load_split_json(REPO_ROOT / "data" / "splits" / "split.json")
    class_to_idx = dict(split_json["metadata"]["class_to_idx"])

    results: dict[str, Any] = {}
    need_conformal = force_conformal or any(
        not (REPO_ROOT / "models" / "metadata" / f"conformal_{b}.json").is_file()
        for b in ("resnet18", "mobilenet_v3_small")
    )
    if need_conformal:
        print("Preloading PlantVillage val/cal/test tensors once into RAM...", flush=True)
        cal_tensors, cal_labels = _load_split_tensors(pv_root, split_json["splits"]["calibration"])
        val_tensors, val_labels = _load_split_tensors(pv_root, split_json["splits"]["val"])
        test_tensors, test_labels = _load_split_tensors(pv_root, split_json["splits"]["test"])
        print(f"Loaded cal={len(cal_labels)}, val={len(val_labels)}, test={len(test_labels)}", flush=True)

        for backbone in ("resnet18", "mobilenet_v3_small"):
            onnx_path = REPO_ROOT / "models" / "exported" / f"{backbone}.onnx"
            temp_path = REPO_ROOT / "models" / "metadata" / f"temperature_{backbone}.json"
            if not onnx_path.is_file() or not temp_path.is_file():
                continue
            temperature = float(json.loads(temp_path.read_text(encoding="utf-8"))["temperature"])
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

            cal_logits = _batched_onnx_logits(sess, cal_tensors)
            cal_probs = softmax_logits(cal_logits, temperature=temperature)
            fit_info = fit_split_conformal(cal_probs, cal_labels, alpha=0.05)

            val_probs = softmax_logits(_batched_onnx_logits(sess, val_tensors), temperature=temperature)
            val_metrics = evaluate_conformal_sets(val_probs, val_labels, fit_info["prob_cutoff"])

            test_probs = softmax_logits(_batched_onnx_logits(sess, test_tensors), temperature=temperature)
            test_metrics = evaluate_conformal_sets(test_probs, test_labels, fit_info["prob_cutoff"])

            payload = {
                "backbone": backbone,
                "temperature": temperature,
                "conformal_fit": fit_info,
                "val_conformal": val_metrics,
                "test_conformal": test_metrics,
            }
            out_path = REPO_ROOT / "models" / "metadata" / f"conformal_{backbone}.json"
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            results[backbone] = payload
            print(
                f"[Conformal {backbone}] q_hat={fit_info['q_hat']:.5f} | "
                f"Test coverage={test_metrics['empirical_coverage']:.4f}",
                flush=True,
            )
    else:
        print("Conformal JSONs already present; proceeding directly to streaming PlantDoc benchmark.", flush=True)

    # PlantDoc Wild-Field Preprocessing Benchmark (streaming in batches of 32 to keep RAM < 150 MB)
    pd_root, pd_records, _ = build_plantdoc_eval_records(
        REPO_ROOT / "configs" / "dataset.yaml",
        class_to_idx=class_to_idx,
    )
    if pd_root is not None and pd_records:
        r18_sess = ort.InferenceSession(
            str(REPO_ROOT / "models" / "exported" / "resnet18.onnx"),
            providers=["CPUExecutionProvider"],
        )
        in_name = r18_sess.get_inputs()[0].name
        r18_temp = float(
            json.loads((REPO_ROOT / "models" / "metadata" / "temperature_resnet18.json").read_text(encoding="utf-8"))["temperature"]
        )
        pd_labels = np.array([int(r["label"]) for r in pd_records], dtype=np.int64)

        base_logits_all, tta_raw_all, iso_logits_all, tta_iso_all = [], [], [], []
        batch_size = 32
        for start in range(0, len(pd_records), batch_size):
            chunk = pd_records[start : start + batch_size]
            b_raw, b_iso = [], []
            tta_raw_views = [[] for _ in range(4)]
            tta_iso_views = [[] for _ in range(4)]

            for rec in chunk:
                with Image.open(pd_root / rec["relative_path"]) as im:
                    im_rgb = im.convert("RGB")
                    # Bound extremely large phone photos cleanly before GrabCut/TTA
                    im_rgb.thumbnail((448, 448), Image.Resampling.BILINEAR)
                    rgb = np.asarray(im_rgb, dtype=np.uint8)
                iso, _, _ = isolate_leaf_foreground(rgb, crop_to_leaf=True)
                b_raw.append(preprocess_rgb_for_imagenet(rgb))
                b_iso.append(preprocess_rgb_for_imagenet(iso))
                rw = build_tta_views(rgb)
                iw = build_tta_views(iso)
                for vi in range(4):
                    tta_raw_views[vi].append(preprocess_rgb_for_imagenet(rw[vi]))
                    tta_iso_views[vi].append(preprocess_rgb_for_imagenet(iw[vi]))

            base_logits_all.append(np.asarray(r18_sess.run(None, {in_name: np.concatenate(b_raw, axis=0)})[0], dtype=np.float64))
            iso_logits_all.append(np.asarray(r18_sess.run(None, {in_name: np.concatenate(b_iso, axis=0)})[0], dtype=np.float64))
            tta_r = sum(np.asarray(r18_sess.run(None, {in_name: np.concatenate(tta_raw_views[vi], axis=0)})[0], dtype=np.float64) for vi in range(4)) / 4.0
            tta_i = sum(np.asarray(r18_sess.run(None, {in_name: np.concatenate(tta_iso_views[vi], axis=0)})[0], dtype=np.float64) for vi in range(4)) / 4.0
            tta_raw_all.append(tta_r)
            tta_iso_all.append(tta_i)
            print(f"PlantDoc batch {min(start + batch_size, len(pd_records))}/{len(pd_records)} complete", flush=True)

        base_logits = np.concatenate(base_logits_all, axis=0)
        tta_raw_logits = np.concatenate(tta_raw_all, axis=0)
        iso_logits = np.concatenate(iso_logits_all, axis=0)
        tta_iso_logits = np.concatenate(tta_iso_all, axis=0)

        def _acc(logits: np.ndarray) -> float:
            preds = np.argmax(softmax_logits(logits, r18_temp), axis=1)
            return float(np.mean(preds == pd_labels))

        field_bench = {
            "dataset": "PlantDoc matched (zero-shot field shift)",
            "num_images": int(len(pd_labels)),
            "backbone": "resnet18.onnx",
            "modes": {
                "baseline_standard_resize": {"accuracy": round(_acc(base_logits), 4)},
                "raw_4crop_tta": {"accuracy": round(_acc(tta_raw_logits), 4)},
                "exg_grabcut_leaf_isolation": {"accuracy": round(_acc(iso_logits), 4)},
                "field_mode_isolation_plus_4tta": {"accuracy": round(_acc(tta_iso_logits), 4)},
            },
        }
        fb_path = REPO_ROOT / "models" / "metadata" / "field_robustness_benchmark.json"
        fb_path.write_text(json.dumps(field_bench, indent=2), encoding="utf-8")
        print("[PlantDoc Field Benchmark]", json.dumps(field_bench["modes"]), flush=True)

    return results


if __name__ == "__main__":
    run_conformal_calibration_and_eval()
