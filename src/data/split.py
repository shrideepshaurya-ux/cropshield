"""Step 3: Deduplicated, leaf-grouped, stratified 70/10/10/10 split with leakage gate."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.audit import (
    discover_dataset_root,
    load_dataset_config,
    partition_plantvillage_classes,
    resolve_repo_root,
    scan_dataset_images,
)
from src.data.phash import (
    find_near_duplicate_pairs,
    summarize_duplicate_clusters,
    uint64_to_hex,
)

SPLIT_ORDER = ("train", "val", "calibration", "test")
_GH_HL_PATTERN = re.compile(r"^(gh_hl leaf \d+)(?:\.\d+)?$", re.IGNORECASE)


def load_leaf_map(pv_root: Path) -> dict[str, list[str]]:
    """Locate and load PlantVillage leaf-map.json if present near pv_root."""
    candidates = [
        pv_root / "leaf-map.json",
        pv_root.parent / "leaf-map.json",
        pv_root.parent.parent / "leaf-map.json",
        pv_root.parent.parent / "leaf_grouping" / "leaf-map.json",
    ]
    for path in candidates:
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                return data
    return {}


def extract_leaf_group_id(
    relative_path: str,
    class_name: str,
    leaf_map: dict[str, list[str]] | None = None,
) -> str:
    """Derive a physical-leaf group identifier to prevent multi-angle leaf leakage."""
    stem = Path(relative_path).stem.replace("_final_masked", "")
    if "___" in stem:
        stem = stem.split("___")[-1]
    ident = stem.split("copy")[0].strip().lower()

    if leaf_map and ident in leaf_map:
        suggestions = leaf_map[ident]
        matched = [s for s in suggestions if class_name in s]
        chosen = matched[0] if matched else suggestions[0]
        return f"{class_name}:::{chosen}"

    gh_match = _GH_HL_PATTERN.match(ident)
    if gh_match:
        return f"{class_name}:::{gh_match.group(1)}"

    return f"{class_name}:::img_{ident}"


def deduplicate_within_class_phash(
    records: list[dict[str, Any]],
    max_hamming_distance: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove within-class pHash near-duplicates, keeping one canonical file per cluster."""
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_class[rec["class_name"]].append(rec)

    drop_paths: set[str] = set()
    dropped_rows: list[dict[str, Any]] = []

    for class_name in sorted(by_class):
        cls_records = sorted(by_class[class_name], key=lambda r: r["relative_path"])
        pairs = find_near_duplicate_pairs(
            cls_records, max_hamming_distance=max_hamming_distance
        )
        summary = summarize_duplicate_clusters(pairs)
        rec_by_path = {r["relative_path"]: r for r in cls_records}

        for cluster in summary["clusters"]:
            members = sorted(cluster["members"])
            canonical = members[0]
            for dup_path in members[1:]:
                drop_paths.add(dup_path)
                dup_rec = rec_by_path[dup_path]
                dropped_rows.append(
                    {
                        "class_name": class_name,
                        "kept_relative_path": canonical,
                        "dropped_relative_path": dup_path,
                        "phash_hex": uint64_to_hex(dup_rec["phash_uint64"]),
                    }
                )

    kept_records = [
        rec
        for rec in sorted(records, key=lambda r: r["relative_path"])
        if rec["relative_path"] not in drop_paths
    ]
    return kept_records, dropped_rows


def assign_stratified_groups(
    records: list[dict[str, Any]],
    split_ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Assign records to splits by group_id, preserving class proportions."""
    ratio_sum = sum(float(split_ratios[k]) for k in SPLIT_ORDER)
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_ORDER}

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_class[rec["class_name"]].append(rec)

    for class_name in sorted(by_class):
        cls_records = by_class[class_name]
        groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in cls_records:
            groups_map[rec["group_id"]].append(rec)

        if len(groups_map) < len(SPLIT_ORDER):
            raise ValueError(
                f"Class '{class_name}' has only {len(groups_map)} unique groups, "
                f"cannot populate all {len(SPLIT_ORDER)} splits."
            )

        # Sort deterministically before shuffling so filesystem order never affects splits
        group_items = [
            (gid, sorted(members, key=lambda r: r["relative_path"]))
            for gid, members in sorted(groups_map.items())
        ]
        rng.shuffle(group_items)

        total_cls = len(cls_records)
        targets = {s: float(split_ratios[s]) * total_cls for s in SPLIT_ORDER}
        counts = {s: 0 for s in SPLIT_ORDER}

        # Guarantee every split receives at least one group first when possible
        for idx, split_name in enumerate(SPLIT_ORDER):
            _gid, members = group_items[idx]
            splits[split_name].extend(members)
            counts[split_name] += len(members)

        # Assign remaining groups to whichever split has highest relative deficit
        for _gid, members in group_items[len(SPLIT_ORDER) :]:
            best_split = max(
                SPLIT_ORDER,
                key=lambda s: (
                    (targets[s] - counts[s]) / max(targets[s], 1e-9),
                    targets[s] - counts[s],
                ),
            )
            splits[best_split].extend(members)
            counts[best_split] += len(members)

    for split_name in SPLIT_ORDER:
        splits[split_name].sort(key=lambda r: r["relative_path"])

    return splits


def verify_no_leakage(
    splits: dict[str, list[dict[str, Any]]],
    max_hamming_distance: int = 4,
    check_phash: bool = True,
) -> dict[str, Any]:
    """Assert zero path overlap, zero group_id overlap, and zero cross-split pHash leakage."""
    split_names = [s for s in SPLIT_ORDER if s in splits]

    path_sets = {s: {r["relative_path"] for r in splits[s]} for s in split_names}
    group_sets = {s: {r["group_id"] for r in splits[s]} for s in split_names}

    for i, sa in enumerate(split_names):
        for sb in split_names[i + 1 :]:
            path_overlap = path_sets[sa] & path_sets[sb]
            assert not path_overlap, (
                f"Path leakage detected between {sa} and {sb}: {sorted(path_overlap)[:5]}"
            )
            group_overlap = group_sets[sa] & group_sets[sb]
            assert not group_overlap, (
                f"Leaf-group leakage detected between {sa} and {sb}: {sorted(group_overlap)[:5]}"
            )

    cross_split_phash_leaks = 0
    if check_phash:
        # Check within each class across all splits
        by_class: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        for s in split_names:
            for rec in splits[s]:
                if rec.get("phash_uint64") is not None:
                    by_class[rec["class_name"]].append((s, rec))

        for class_name, items in sorted(by_class.items()):
            split_by_path = {rec["relative_path"]: s for s, rec in items}
            cls_records = [rec for _s, rec in items]
            pairs = find_near_duplicate_pairs(
                cls_records, max_hamming_distance=max_hamming_distance
            )
            for p in pairs:
                sa = split_by_path[p["path_a"]]
                sb = split_by_path[p["path_b"]]
                if sa != sb:
                    cross_split_phash_leaks += 1
                    raise AssertionError(
                        f"Cross-split pHash leakage in '{class_name}': "
                        f"{p['path_a']} ({sa}) <-> {p['path_b']} ({sb}), "
                        f"hamming={p['hamming_distance']}"
                    )

    return {
        "zero_path_overlap": True,
        "zero_group_overlap": True,
        "zero_cross_split_within_class_phash_leakage": check_phash,
        "cross_split_phash_leaks": cross_split_phash_leaks,
    }


def build_and_save_splits(
    config_path: Path,
    plantvillage_override: str | None = None,
) -> dict[str, Any]:
    """Run deduplication, stratified group splitting, leakage checks, and save split.json."""
    repo_root = resolve_repo_root(config_path)
    cfg = load_dataset_config(config_path)

    seed = int(cfg.get("seed", 42))
    target_crops = list(cfg.get("target_crops", ["Tomato", "Grape"]))
    target_crops_low = {c.strip().lower() for c in target_crops}
    max_hamming = int(cfg.get("deduplication", {}).get("max_hamming_distance", 4))
    split_ratios = dict(cfg.get("splits", {"train": 0.70, "val": 0.10, "calibration": 0.10, "test": 0.10}))

    pv_cfg = cfg["datasets"]["plantvillage"]
    pv_root, _notes = discover_dataset_root(
        repo_root,
        plantvillage_override or pv_cfg.get("root"),
        preferred_subdirs=pv_cfg.get("preferred_subdirs"),
        kaggle_keywords=("plantvillage", "plant-village", "plant_village"),
        kaggle_input_root=Path(cfg.get("kaggle_input_root", "/kaggle/input")),
    )
    if pv_root is None:
        raise FileNotFoundError(
            "PlantVillage dataset not found. Run Step 2 audit or pass --plantvillage-dir."
        )

    target_folder_names = {
        p.name
        for p in pv_root.iterdir()
        if p.is_dir()
        and "___" in p.name
        and p.name.split("___", 1)[0].strip().lower() in target_crops_low
    }
    pv_scan = scan_dataset_images(
        pv_root,
        dataset_label="plantvillage",
        compute_hashes=True,
        allowed_classes=target_folder_names,
    )
    pv_partition = partition_plantvillage_classes(
        pv_scan["class_counts"], target_crops=target_crops
    )
    target_class_names = sorted(pv_partition["target_classes"].keys())
    target_class_set = set(target_class_names)
    class_to_idx = {cls: idx for idx, cls in enumerate(target_class_names)}

    leaf_map = load_leaf_map(pv_root)
    target_records = [
        rec for rec in pv_scan["records"] if rec["class_name"] in target_class_set
    ]

    kept_records, dropped_dups = deduplicate_within_class_phash(
        target_records, max_hamming_distance=max_hamming
    )
    for rec in kept_records:
        rec["label"] = class_to_idx[rec["class_name"]]
        rec["group_id"] = extract_leaf_group_id(
            rec["relative_path"], rec["class_name"], leaf_map=leaf_map
        )

    splits = assign_stratified_groups(
        kept_records, split_ratios=split_ratios, seed=seed
    )
    leakage_report = verify_no_leakage(
        splits, max_hamming_distance=max_hamming, check_phash=True
    )

    counts_by_split = {s: len(splits[s]) for s in SPLIT_ORDER}
    per_class_counts: dict[str, dict[str, int]] = {}
    for cls in target_class_names:
        per_class_counts[cls] = {
            s: sum(1 for r in splits[s] if r["class_name"] == cls)
            for s in SPLIT_ORDER
        }

    # Strip temporary integer hash from JSON records (store clean hex if helpful or keep compact)
    serialized_splits = {
        s: [
            {
                "relative_path": r["relative_path"],
                "class_name": r["class_name"],
                "label": r["label"],
                "group_id": r["group_id"],
                "phash": uint64_to_hex(r["phash_uint64"]),
            }
            for r in splits[s]
        ]
        for s in SPLIT_ORDER
    }

    split_payload = {
        "metadata": {
            "seed": seed,
            "dataset_name": "plantvillage",
            "target_crops": target_crops,
            "classes": target_class_names,
            "class_to_idx": class_to_idx,
            "split_ratios": split_ratios,
            "deduplication": {
                "method": "phash_within_class_cluster",
                "max_hamming_distance": max_hamming,
                "original_target_images": len(target_records),
                "removed_within_class_duplicates": len(dropped_dups),
                "retained_target_images": len(kept_records),
                "leaf_map_used": bool(leaf_map),
                "unique_leaf_groups_retained": len({r["group_id"] for r in kept_records}),
            },
            "counts_by_split": counts_by_split,
            "per_class_counts": per_class_counts,
            "leakage_checks": leakage_report,
            "dropped_duplicates_sample": dropped_dups,
        },
        "splits": serialized_splits,
    }

    split_out_path = repo_root / cfg["outputs"]["split_json"]
    split_out_path.parent.mkdir(parents=True, exist_ok=True)
    split_out_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    return split_payload
