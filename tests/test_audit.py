"""Unit tests for Step 2 perceptual hashing and dataset audit utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.audit import (
    map_plantdoc_classes,
    partition_plantvillage_classes,
    run_dataset_audit,
    scan_dataset_images,
)
from src.data.phash import (
    _find_pairs_pigeonhole,
    compute_phash_uint64,
    find_near_duplicate_pairs,
    hamming_distance_uint64,
    summarize_duplicate_clusters,
)


def _make_pattern_image(seed: int, size: tuple[int, int] = (64, 64)) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_phash_detects_identical_and_near_duplicate_images() -> None:
    img_a = _make_pattern_image(seed=42, size=(96, 96))
    # Slight brightness perturbation creates a near-duplicate
    arr_near = np.clip(np.asarray(img_a, dtype=np.int16) + 4, 0, 255).astype(np.uint8)
    img_near = Image.fromarray(arr_near, mode="RGB")
    img_diff = _make_pattern_image(seed=999, size=(96, 96))

    h_a = compute_phash_uint64(img_a)
    h_near = compute_phash_uint64(img_near)
    h_diff = compute_phash_uint64(img_diff)

    assert hamming_distance_uint64(h_a, h_a) == 0
    assert hamming_distance_uint64(h_a, h_near) <= 4
    assert hamming_distance_uint64(h_a, h_diff) > 4

    records = [
        {"relative_path": "c1/a.jpg", "class_name": "Tomato___healthy", "phash_uint64": h_a},
        {"relative_path": "c1/a_near.jpg", "class_name": "Tomato___healthy", "phash_uint64": h_near},
        {"relative_path": "c2/b.jpg", "class_name": "Tomato___Early_blight", "phash_uint64": h_a},
        {"relative_path": "c2/diff.jpg", "class_name": "Tomato___Early_blight", "phash_uint64": h_diff},
    ]
    pairs = find_near_duplicate_pairs(records, max_hamming_distance=4, block_size=2)
    summary = summarize_duplicate_clusters(pairs)

    assert summary["total_pairs"] == 3
    assert summary["within_class_pairs"] == 1
    assert summary["cross_class_pairs"] == 2
    assert summary["num_clusters"] == 1
    assert summary["clusters"][0]["cross_class"] is True


def test_pigeonhole_search_matches_bruteforce_exactly() -> None:
    rng = np.random.default_rng(42)
    base_hashes = rng.integers(0, 2**64, size=80, dtype=np.uint64)
    # Inject synthetic near-duplicates within Hamming distance <= 4
    injected = [int(base_hashes[0]) ^ 0b1011, int(base_hashes[10]) ^ 0b1111, int(base_hashes[25])]
    all_hashes = [int(x) for x in base_hashes] + injected
    recs = [
        {"relative_path": f"c/{i}.jpg", "class_name": f"cls_{i % 3}", "phash_uint64": h}
        for i, h in enumerate(all_hashes)
    ]

    fast_pairs = {(p["path_a"], p["path_b"], p["hamming_distance"]) for p in _find_pairs_pigeonhole(recs, 4)}
    brute_pairs = set()
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            d = hamming_distance_uint64(recs[i]["phash_uint64"], recs[j]["phash_uint64"])
            if d <= 4:
                brute_pairs.add((recs[i]["relative_path"], recs[j]["relative_path"], d))

    assert fast_pairs == brute_pairs
    assert len(fast_pairs) >= 3


def test_partition_and_plantdoc_mapping_handles_tomato_only_and_aliases() -> None:
    pv_counts = {
        "Tomato___healthy": {"all": 10},
        "Tomato___Early_blight": {"all": 10},
        "Tomato___Tomato_YellowLeaf__Curl_Virus": {"all": 10},
        "Grape___Black_rot": {"all": 10},
        "Apple___Apple_scab": {"all": 10},
    }
    part = partition_plantvillage_classes(pv_counts, target_crops=["Tomato", "Grape"])
    assert set(part["target_classes"].keys()) == {
        "Tomato___healthy",
        "Tomato___Early_blight",
        "Tomato___Tomato_YellowLeaf__Curl_Virus",
        "Grape___Black_rot",
    }
    assert part["ood_crops_seen"] == ["Apple"]

    pd_counts = {
        "Tomato leaf": {"train": 5, "test": 2},
        "Tomato Early blight leaf": {"train": 4, "test": 1},
        "Tomato leaf yellow virus": {"train": 3, "test": 1},
        "Apple Scab Leaf": {"train": 6, "test": 2},
    }
    mapping = map_plantdoc_classes(
        pd_counts,
        pv_target_classes=list(part["target_classes"].keys()),
        target_crops=["Tomato", "Grape"],
    )
    row_by_name = {r["plantdoc_class"]: r for r in mapping["rows"]}
    assert row_by_name["Tomato leaf"]["mapped_plantvillage_class"] == "Tomato___healthy"
    assert row_by_name["Tomato Early blight leaf"]["mapped_plantvillage_class"] == "Tomato___Early_blight"
    assert (
        row_by_name["Tomato leaf yellow virus"]["mapped_plantvillage_class"]
        == "Tomato___Tomato_YellowLeaf__Curl_Virus"
    )
    assert row_by_name["Apple Scab Leaf"]["status"] == "DROPPED_NON_TARGET_CROP"
    assert mapping["matched_grape_classes"] == []
    assert "Tomato only" in mapping["coverage_note"]


def test_run_dataset_audit_handles_corrupt_images_and_color_subdir(tmp_path: Path) -> None:
    # Build mini fake repo with configs/dataset.yaml
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    pv_color = repo / "data" / "raw" / "plantvillage" / "color"
    pv_gray = repo / "data" / "raw" / "plantvillage" / "grayscale"
    (pv_color / "Tomato___healthy").mkdir(parents=True)
    (pv_color / "Apple___healthy").mkdir(parents=True)
    (pv_gray / "Tomato___healthy").mkdir(parents=True)

    _make_pattern_image(seed=1).save(pv_color / "Tomato___healthy" / "img1.jpg")
    _make_pattern_image(seed=1).save(pv_color / "Tomato___healthy" / "img1_copy.jpg")
    _make_pattern_image(seed=2).save(pv_color / "Apple___healthy" / "apple1.jpg")
    # Write a corrupt image file that must be flagged and skipped
    (pv_color / "Tomato___healthy" / "broken.jpg").write_bytes(b"not-an-image")
    # Should be ignored because color/ is preferred over grayscale/
    _make_pattern_image(seed=3).save(pv_gray / "Tomato___healthy" / "gray_ignored.jpg")

    pd_dir = repo / "data" / "raw" / "plantdoc"
    (pd_dir / "train" / "Tomato leaf").mkdir(parents=True)
    (pd_dir / "test" / "Tomato leaf").mkdir(parents=True)
    _make_pattern_image(seed=4).save(pd_dir / "train" / "Tomato leaf" / "t1.jpg")
    _make_pattern_image(seed=5).save(pd_dir / "test" / "Tomato leaf" / "t2.jpg")

    cfg_path = repo / "configs" / "dataset.yaml"
    cfg_path.write_text(
        """
seed: 42
datasets:
  plantvillage:
    root: "data/raw/plantvillage"
    preferred_subdirs: ["color", "PlantVillage"]
  plantdoc:
    root: "data/raw/plantdoc"
    preferred_subdirs: ["PlantDoc-Dataset"]
  non_leaf_ood:
    root: "data/raw/non_leaf"
target_crops: ["Tomato", "Grape"]
deduplication:
  max_hamming_distance: 4
outputs:
  annotations_dir: "data/annotations"
  splits_dir: "data/splits"
  audit_json: "data/annotations/dataset_audit.json"
  class_distribution_csv: "data/annotations/class_distribution.csv"
  phash_duplicates_csv: "data/annotations/phash_duplicates.csv"
  plantdoc_mapping_csv: "data/annotations/plantdoc_mapping.csv"
  sources_markdown: "data/annotations/dataset_sources.md"
  split_json: "data/splits/split.json"
""".strip(),
        encoding="utf-8",
    )

    summary = run_dataset_audit(cfg_path)
    pv = summary["datasets"]["plantvillage"]
    assert pv["found"] is True
    assert pv["resolved_root"].endswith("color")
    assert pv["total_valid_images"] == 3
    assert pv["total_corrupt_images"] == 1
    assert pv["partition"]["target_total_images"] == 2
    assert pv["partition"]["ood_total_images"] == 1
    assert pv["target_phash_duplicates"]["exact_pairs"] == 1

    pd_info = summary["datasets"]["plantdoc"]
    assert pd_info["found"] is True
    assert pd_info["total_valid_images"] == 2
    assert (repo / "data" / "annotations" / "dataset_audit.json").is_file()
    loaded = json.loads((repo / "data" / "annotations" / "dataset_audit.json").read_text(encoding="utf-8"))
    assert loaded["plantdoc_mapping"]["matched_tomato_classes"] == ["Tomato___healthy"]
