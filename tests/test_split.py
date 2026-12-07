"""Unit tests for Step 3 deduplication, stratified group splits, and leakage gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.split import (
    assign_stratified_groups,
    build_and_save_splits,
    deduplicate_within_class_phash,
    extract_leaf_group_id,
    verify_no_leakage,
)


def _save_pattern_jpg(path: Path, seed: int, delta: int = 0) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 245, size=(64, 64, 3), dtype=np.uint8)
    if delta:
        arr = np.clip(arr.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def test_deduplicate_and_leaf_grouping_prevents_leakage() -> None:
    records = [
        {"relative_path": "Tomato___healthy/a1.jpg", "class_name": "Tomato___healthy", "phash_uint64": 0x1111111111111111},
        {"relative_path": "Tomato___healthy/a2.jpg", "class_name": "Tomato___healthy", "phash_uint64": 0x1111111111111111},
        {"relative_path": "Tomato___healthy/b1.jpg", "class_name": "Tomato___healthy", "phash_uint64": 0xAAAAAAAAAAAAAAAA},
    ]
    kept, dropped = deduplicate_within_class_phash(records, max_hamming_distance=4)
    assert len(kept) == 2
    assert len(dropped) == 1
    assert dropped[0]["kept_relative_path"] == "Tomato___healthy/a1.jpg"
    assert dropped[0]["dropped_relative_path"] == "Tomato___healthy/a2.jpg"

    lmap = {"leaf 10": ["Tomato___healthy:::10.0"], "leaf 11": ["Tomato___healthy:::10.0"]}
    g1 = extract_leaf_group_id("Tomato___healthy/uuid1___Leaf 10.JPG", "Tomato___healthy", lmap)
    g2 = extract_leaf_group_id("Tomato___healthy/uuid2___Leaf 11.JPG", "Tomato___healthy", lmap)
    assert g1 == g2

    gh1 = extract_leaf_group_id("Tomato___healthy/u1___GH_HL Leaf 259.JPG", "Tomato___healthy")
    gh2 = extract_leaf_group_id("Tomato___healthy/u2___GH_HL Leaf 259.1.JPG", "Tomato___healthy")
    assert gh1 == gh2


def test_stratified_group_split_determinism_and_leakage_gate_assertions() -> None:
    ratios = {"train": 0.70, "val": 0.10, "calibration": 0.10, "test": 0.10}
    records = []
    for cls_idx, cls_name in enumerate(("Tomato___healthy", "Grape___Black_rot")):
        for g in range(20):
            for v in range(2):
                records.append(
                    {
                        "relative_path": f"{cls_name}/g{g:02d}_v{v}.jpg",
                        "class_name": cls_name,
                        "label": cls_idx,
                        "group_id": f"{cls_name}:::g{g:02d}",
                        "phash_uint64": ((cls_idx + 1) << 56) ^ (g * 0x0101010101010101) ^ (v * 0x0F0F),
                    }
                )

    splits_1 = assign_stratified_groups(records, ratios, seed=42)
    splits_2 = assign_stratified_groups(records, ratios, seed=42)
    assert [r["relative_path"] for r in splits_1["train"]] == [r["relative_path"] for r in splits_2["train"]]
    assert len(splits_1["train"]) == 56
    assert len(splits_1["val"]) == 8
    assert len(splits_1["calibration"]) == 8
    assert len(splits_1["test"]) == 8

    report = verify_no_leakage(splits_1, max_hamming_distance=4, check_phash=True)
    assert report["zero_path_overlap"] is True
    assert report["zero_group_overlap"] is True

    # Inject group leakage across splits -> gate must raise AssertionError
    bad_splits = {k: list(v) for k, v in splits_1.items()}
    leaked = dict(bad_splits["train"][0])
    leaked["relative_path"] = "Tomato___healthy/extra_same_group.jpg"
    bad_splits["test"].append(leaked)
    with pytest.raises(AssertionError, match="Leaf-group leakage"):
        verify_no_leakage(bad_splits, max_hamming_distance=4, check_phash=False)

    # Inject cross-split pHash leakage with a distinct group_id -> gate must raise AssertionError
    bad_phash = {k: list(v) for k, v in splits_1.items()}
    leaked_p = dict(bad_phash["train"][0])
    leaked_p["relative_path"] = "Tomato___healthy/copied_other_group.jpg"
    leaked_p["group_id"] = "Tomato___healthy:::distinct_group"
    bad_phash["val"].append(leaked_p)
    with pytest.raises(AssertionError, match="pHash leakage"):
        verify_no_leakage(bad_phash, max_hamming_distance=4, check_phash=True)


def test_build_and_save_splits_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    pv_color = repo / "data" / "raw" / "plantvillage" / "raw" / "color"

    # Build 2 classes with 12 distinct images each + 1 exact duplicate
    for cls_seed_offset, cls_name in enumerate(("Grape___healthy", "Tomato___healthy")):
        for idx in range(12):
            _save_pattern_jpg(pv_color / cls_name / f"leaf_{idx:02d}.jpg", seed=100 * (cls_seed_offset + 1) + idx)
    # Add near-duplicate copy in Tomato___healthy
    _save_pattern_jpg(pv_color / "Tomato___healthy" / "leaf_00_dup.jpg", seed=200, delta=2)

    cfg_path = repo / "configs" / "dataset.yaml"
    cfg_path.write_text(
        """
seed: 42
datasets:
  plantvillage:
    root: "data/raw/plantvillage"
    preferred_subdirs: ["color", "PlantVillage", "raw/color"]
  plantdoc:
    root: "data/raw/plantdoc"
  non_leaf_ood:
    root: "data/raw/non_leaf"
target_crops: ["Tomato", "Grape"]
deduplication:
  max_hamming_distance: 4
splits:
  train: 0.70
  val: 0.10
  calibration: 0.10
  test: 0.10
outputs:
  annotations_dir: "data/annotations"
  splits_dir: "data/splits"
  split_json: "data/splits/split.json"
""".strip(),
        encoding="utf-8",
    )

    payload = build_and_save_splits(cfg_path)
    dedup = payload["metadata"]["deduplication"]
    assert dedup["original_target_images"] == 25
    assert dedup["removed_within_class_duplicates"] == 1
    assert dedup["retained_target_images"] == 24
    assert (repo / "data" / "splits" / "split.json").is_file()
    loaded = json.loads((repo / "data" / "splits" / "split.json").read_text(encoding="utf-8"))
    assert loaded["metadata"]["leakage_checks"]["zero_group_overlap"] is True
