"""Dataset audit utilities for PlantVillage, PlantDoc, and OOD image folders."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from src.data.phash import (
    compute_phash_uint64,
    find_near_duplicate_pairs,
    summarize_duplicate_clusters,
    uint64_to_hex,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
METADATA_FILENAMES = (
    "license",
    "licence",
    "readme",
    "dataset-metadata.json",
    "citation",
    "notice",
)

# Explicit linguistic synonyms for common PlantDoc vs PlantVillage phrasing differences.
# Matched ONLY against actual PlantVillage target classes found on disk.
_DISEASE_ALIASES: dict[str, list[str]] = {
    "healthy": ["leaf", "healthy"],
    "spider_mites_two_spotted_spider_mite": ["two_spotted_spider_mites", "spider_mites"],
    "tomato_yellow_leaf_curl_virus": [
        "yellow_virus",
        "leaf_yellow_virus",
        "yellow_leaf_curl_virus",
        "tomato_yellowleaf_curl_virus",
    ],
    "tomato_mosaic_virus": ["mosaic_virus"],
    "mold_leaf": ["leaf_mold", "mold_leaf"],
}


def resolve_repo_root(start: Path | None = None) -> Path:
    """Resolve repository root by locating the configs/ folder upward."""
    current = (start or Path(__file__)).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "configs" / "dataset.yaml").is_file():
            return candidate
    return Path(__file__).resolve().parents[2]


def load_dataset_config(config_path: Path) -> dict[str, Any]:
    """Load YAML dataset configuration."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return data


def _descend_preferred_subdir(
    root: Path,
    preferred_subdirs: list[str] | None,
    max_depth: int = 3,
) -> tuple[Path, list[str]]:
    """Select preferred subdirectory (e.g. PlantVillage 'color/') when present."""
    notes: list[str] = []
    current = root

    for _depth in range(max_depth):
        if preferred_subdirs:
            matched_pref = False
            for rel_sub in preferred_subdirs:
                candidate = current / rel_sub
                if candidate.is_dir():
                    notes.append(f"Selected preferred subdirectory '{rel_sub}' inside '{current}'.")
                    current = candidate
                    matched_pref = True
                    break
            if matched_pref:
                continue

        child_dirs = [p for p in current.iterdir() if p.is_dir()]
        has_direct_images = any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            for p in current.iterdir()
        )
        if len(child_dirs) == 1 and not has_direct_images:
            only_child = child_dirs[0]
            child_has_subdirs = any(p.is_dir() for p in only_child.iterdir())
            if child_has_subdirs and "___" not in only_child.name and only_child.name.lower() not in (
                "train",
                "test",
                "val",
                "valid",
                "validation",
            ):
                notes.append(f"Descended into single wrapper directory '{only_child.name}'.")
                current = only_child
                continue
        break

    return current, notes


def discover_dataset_root(
    repo_root: Path,
    configured_path: str | None,
    preferred_subdirs: list[str] | None = None,
    kaggle_keywords: tuple[str, ...] = (),
    kaggle_input_root: Path = Path("/kaggle/input"),
) -> tuple[Path | None, list[str]]:
    """Resolve dataset directory from config/CLI path or Kaggle /kaggle/input fallback."""
    notes: list[str] = []
    if configured_path:
        raw_path = Path(configured_path)
        candidate = raw_path if raw_path.is_absolute() else (repo_root / raw_path)
        if candidate.is_dir():
            resolved, sub_notes = _descend_preferred_subdir(candidate, preferred_subdirs)
            notes.extend(sub_notes)
            return resolved, notes
        notes.append(f"Configured path not found: {candidate}")

    if kaggle_keywords and kaggle_input_root.is_dir():
        matches: list[Path] = []
        for entry in sorted(kaggle_input_root.iterdir()):
            if not entry.is_dir():
                continue
            low_name = entry.name.lower()
            if any(kw in low_name for kw in kaggle_keywords):
                matches.append(entry)
        if matches:
            chosen = matches[0]
            notes.append(f"Auto-discovered Kaggle dataset directory: {chosen}")
            resolved, sub_notes = _descend_preferred_subdir(chosen, preferred_subdirs)
            notes.extend(sub_notes)
            return resolved, notes

    return None, notes


def _validate_image_file(
    path: Path,
    compute_hash: bool = True,
) -> tuple[bool, tuple[int, int] | None, str | None, int | None, str | None]:
    """Validate readability in a single file open and optionally compute pHash."""
    try:
        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            if compute_hash:
                rgb = img.convert("RGB")
                phash_val = compute_phash_uint64(rgb)
            else:
                img.load()
                phash_val = None
        return True, (width, height), mode, phash_val, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, None, None, None, f"{type(exc).__name__}: {exc}"


def scan_dataset_images(
    dataset_root: Path,
    dataset_label: str,
    compute_hashes: bool = True,
    allowed_classes: set[str] | None = None,
    hash_class_predicate: Any | None = None,
    progress_every: int = 5000,
) -> dict[str, Any]:
    """Scan a classification or flat image folder for class counts, integrity, and pHashes."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")

    subdirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
    subdir_names_lower = {p.name.lower(): p for p in subdirs}

    # Detect train/test split structure (typical for PlantDoc)
    split_folders: list[tuple[str, Path]] = []
    if "train" in subdir_names_lower or "test" in subdir_names_lower:
        layout = "train_test_classes"
        for split_key in ("train", "test", "val", "valid", "validation"):
            if split_key in subdir_names_lower:
                split_folders.append((split_key, subdir_names_lower[split_key]))
    elif subdirs:
        layout = "flat_classes"
        split_folders.append(("all", dataset_root))
    else:
        layout = "flat_images"
        split_folders.append(("all", dataset_root))

    class_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    records: list[dict[str, Any]] = []
    corrupt_files: list[dict[str, str]] = []
    non_image_files: list[str] = []
    resolution_counter: Counter[str] = Counter()
    mode_counter: Counter[str] = Counter()

    for split_name, split_dir in split_folders:
        if layout == "flat_images":
            class_dirs = [(dataset_label, split_dir)]
        else:
            class_dirs = [
                (p.name, p)
                for p in sorted(split_dir.iterdir())
                if p.is_dir()
            ]

        for class_name, class_dir in class_dirs:
            if allowed_classes is not None and class_name not in allowed_classes:
                continue
            need_hash = compute_hashes and (
                hash_class_predicate is None or bool(hash_class_predicate(class_name))
            )

            for file_path in sorted(class_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    non_image_files.append(file_path.relative_to(dataset_root).as_posix())
                    continue

                rel_path = file_path.relative_to(dataset_root).as_posix()
                ok, size, mode, phash_val, err = _validate_image_file(
                    file_path, compute_hash=need_hash
                )

                if not ok:
                    corrupt_files.append({"relative_path": rel_path, "error": err or "Unknown"})
                    continue

                assert size is not None and mode is not None
                class_counts[class_name][split_name] += 1
                resolution_counter[f"{size[0]}x{size[1]}"] += 1
                mode_counter[mode] += 1

                records.append(
                    {
                        "dataset": dataset_label,
                        "split_folder": split_name,
                        "class_name": class_name,
                        "relative_path": rel_path,
                        "width": size[0],
                        "height": size[1],
                        "mode": mode,
                        "phash_uint64": phash_val,
                    }
                )
                if progress_every and len(records) % progress_every == 0:
                    print(
                        f"[{dataset_label}] scanned {len(records)} valid images...",
                        flush=True,
                    )

    return {
        "dataset": dataset_label,
        "root": str(dataset_root),
        "layout": layout,
        "total_valid_images": len(records),
        "total_corrupt_images": len(corrupt_files),
        "non_image_files_count": len(non_image_files),
        "non_image_files_sample": non_image_files[:20],
        "corrupt_files": corrupt_files,
        "class_counts": {k: dict(v) for k, v in sorted(class_counts.items())},
        "top_resolutions": dict(resolution_counter.most_common(10)),
        "color_modes": dict(mode_counter),
        "records": records,
    }


def partition_plantvillage_classes(
    class_counts: dict[str, dict[str, int]],
    target_crops: list[str],
) -> dict[str, Any]:
    """Separate PlantVillage folders into target crops, OOD crops, and unrecognized folders."""
    target_set = {c.strip().lower() for c in target_crops}
    target_classes: dict[str, int] = {}
    ood_crop_classes: dict[str, int] = {}
    unrecognized_classes: dict[str, int] = {}
    ood_crops_seen: set[str] = set()

    for class_name, split_map in sorted(class_counts.items()):
        total = sum(split_map.values())
        if "___" not in class_name:
            unrecognized_classes[class_name] = total
            continue
        crop, _disease = class_name.split("___", 1)
        crop_low = crop.strip().lower()
        if crop_low in target_set:
            target_classes[class_name] = total
        else:
            ood_crop_classes[class_name] = total
            ood_crops_seen.add(crop.strip())

    return {
        "target_classes": target_classes,
        "target_total_images": sum(target_classes.values()),
        "ood_crop_classes": ood_crop_classes,
        "ood_total_images": sum(ood_crop_classes.values()),
        "ood_crops_seen": sorted(ood_crops_seen),
        "unrecognized_classes": unrecognized_classes,
    }


def _normalize_text(text: str) -> str:
    """Normalize folder name into underscore-separated lowercase alphanumeric tokens."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return re.sub(r"_+", "_", cleaned)


def _canonical_disease_variants(disease_norm: str) -> set[str]:
    """Generate normalized alias forms for a PlantVillage or PlantDoc disease phrase."""
    variants = {disease_norm}
    for canonical, aliases in _DISEASE_ALIASES.items():
        if disease_norm == canonical or disease_norm in aliases:
            variants.add(canonical)
            variants.update(aliases)
    # Remove redundant "leaf" word variant as an extra fallback key
    tokens = [t for t in disease_norm.split("_") if t != "leaf"]
    if tokens:
        variants.add("_".join(tokens))
    return variants


def map_plantdoc_classes(
    plantdoc_class_counts: dict[str, dict[str, int]],
    pv_target_classes: list[str],
    target_crops: list[str],
) -> dict[str, Any]:
    """Map PlantDoc class names to discovered PlantVillage target classes transparently."""
    target_crops_low = {c.strip().lower() for c in target_crops}

    # Build lookup index from actual PlantVillage target folders on disk
    pv_lookup: dict[tuple[str, str], str] = {}
    for pv_cls in pv_target_classes:
        if "___" not in pv_cls:
            continue
        crop, disease = pv_cls.split("___", 1)
        crop_low = crop.strip().lower()
        disease_norm = _normalize_text(disease)
        for variant in _canonical_disease_variants(disease_norm):
            pv_lookup[(crop_low, variant)] = pv_cls

    rows: list[dict[str, Any]] = []
    matched_by_crop: dict[str, set[str]] = defaultdict(set)
    dropped_classes: list[str] = []
    unmapped_target_crop_classes: list[str] = []

    for pd_cls, split_map in sorted(plantdoc_class_counts.items()):
        total = sum(split_map.values())
        pd_norm = _normalize_text(pd_cls)
        tokens = pd_norm.split("_")

        matched_crop = next((c for c in sorted(target_crops_low) if c in tokens), None)
        if matched_crop is None:
            dropped_classes.append(pd_cls)
            rows.append(
                {
                    "plantdoc_class": pd_cls,
                    "train_count": split_map.get("train", 0),
                    "test_count": split_map.get("test", 0),
                    "total_count": total,
                    "detected_crop": "other",
                    "status": "DROPPED_NON_TARGET_CROP",
                    "mapped_plantvillage_class": "",
                    "match_reason": "Crop prefix/token is not Tomato or Grape",
                }
            )
            continue

        # Strip crop token (and leading 'leaf' token if followed by disease tokens)
        remainder_tokens = [t for t in tokens if t != matched_crop]
        if not remainder_tokens:
            remainder_norm = "healthy"
        elif remainder_tokens == ["leaf"]:
            remainder_norm = "healthy"
        else:
            if remainder_tokens[0] == "leaf" and len(remainder_tokens) > 1:
                remainder_tokens = remainder_tokens[1:]
            remainder_norm = "_".join(remainder_tokens)

        mapped_pv = None
        match_reason = ""
        for variant in _canonical_disease_variants(remainder_norm):
            if (matched_crop, variant) in pv_lookup:
                mapped_pv = pv_lookup[(matched_crop, variant)]
                match_reason = f"Normalized match via '{variant}'"
                break

        if mapped_pv is not None:
            matched_by_crop[matched_crop].add(mapped_pv)
            status = "MATCHED"
        else:
            unmapped_target_crop_classes.append(pd_cls)
            status = "UNMAPPED_TARGET_CROP"
            match_reason = (
                f"Target crop '{matched_crop}' detected, but disease '{remainder_norm}' "
                "did not match any discovered PlantVillage class"
            )

        rows.append(
            {
                "plantdoc_class": pd_cls,
                "train_count": split_map.get("train", 0),
                "test_count": split_map.get("test", 0),
                "total_count": total,
                "detected_crop": matched_crop,
                "status": status,
                "mapped_plantvillage_class": mapped_pv or "",
                "match_reason": match_reason,
            }
        )

    grape_matches = sorted(matched_by_crop.get("grape", set()))
    tomato_matches = sorted(matched_by_crop.get("tomato", set()))
    coverage_note = (
        "Grape has 0 matching classes in PlantDoc; domain-shift evaluation covers Tomato only."
        if not grape_matches
        else f"Matched {len(tomato_matches)} Tomato classes and {len(grape_matches)} Grape classes in PlantDoc."
    )

    return {
        "rows": rows,
        "matched_tomato_classes": tomato_matches,
        "matched_grape_classes": grape_matches,
        "unmapped_target_crop_classes": unmapped_target_crop_classes,
        "dropped_classes": dropped_classes,
        "coverage_note": coverage_note,
    }


def collect_source_metadata(root: Path | None) -> dict[str, Any]:
    """Scan dataset root and immediate parent for licence/readme/metadata files."""
    if root is None or not root.is_dir():
        return {"found": False, "metadata_files": [], "kaggle_metadata": None}

    search_dirs = [root]
    ancestor = root
    for _ in range(2):
        ancestor = ancestor.parent
        if ancestor == ancestor.parent or ancestor.name.lower() in ("input", "data"):
            break
        if ancestor.name.lower() == "raw" and ancestor.parent.name.lower() == "data":
            break
        search_dirs.append(ancestor)

    found_files: list[str] = []
    kaggle_meta: dict[str, Any] | None = None

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if any(key in low for key in METADATA_FILENAMES):
                found_files.append(str(entry))
                if low == "dataset-metadata.json":
                    try:
                        with entry.open("r", encoding="utf-8") as handle:
                            kaggle_meta = json.load(handle)
                    except (OSError, json.JSONDecodeError):
                        kaggle_meta = None

    return {
        "found": True,
        "metadata_files": found_files,
        "kaggle_metadata": kaggle_meta,
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_sources_markdown(
    path: Path,
    cfg: dict[str, Any],
    audit_summary: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Dataset Sources, Versions, Licences & Audit Notes",
        "",
        "> Note: PlantVillage contains lab-style leaf photos on plain backgrounds and cannot justify field-robustness claims.",
        "",
    ]

    for key, label in (
        ("plantvillage", "PlantVillage"),
        ("plantdoc", "PlantDoc"),
        ("non_leaf_ood", "Non-Leaf OOD"),
    ):
        ds_cfg = cfg["datasets"].get(key, {})
        ds_info = audit_summary["datasets"].get(key, {})
        meta = ds_info.get("source_metadata", {})
        lines.extend(
            [
                f"## {label}",
                f"- **Resolved path:** `{ds_info.get('resolved_root', 'NOT_FOUND')}`",
                f"- **Configured source:** {ds_cfg.get('source_name', 'TODO_VERIFY_FROM_SOURCE')}",
                f"- **Configured version:** {ds_cfg.get('version', 'TODO_VERIFY_FROM_SOURCE')}",
                f"- **Configured licence:** {ds_cfg.get('licence', 'TODO_VERIFY_FROM_SOURCE')}",
                f"- **Valid images audited:** {ds_info.get('total_valid_images', 0)}",
                f"- **Metadata files found on disk:** {meta.get('metadata_files', [])}",
            ]
        )
        if ds_cfg.get("domain_note"):
            lines.append(f"- **Domain note:** {ds_cfg['domain_note']}")
        if meta.get("kaggle_metadata"):
            kmeta = meta["kaggle_metadata"]
            lines.append(
                f"- **Kaggle metadata title/id/licenses:** {kmeta.get('title')} | {kmeta.get('id')} | {kmeta.get('licenses')}"
            )
        lines.append("")

    if audit_summary.get("plantdoc_mapping"):
        lines.extend(
            [
                "## PlantDoc Domain-Shift Coverage Note",
                f"- {audit_summary['plantdoc_mapping']['coverage_note']}",
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def run_dataset_audit(
    config_path: Path,
    plantvillage_override: str | None = None,
    plantdoc_override: str | None = None,
    non_leaf_override: str | None = None,
    max_hamming_override: int | None = None,
    skip_phash: bool = False,
) -> dict[str, Any]:
    """Run complete read-only dataset audit and write annotation artifacts."""
    repo_root = resolve_repo_root(config_path)
    cfg = load_dataset_config(config_path)

    target_crops = list(cfg.get("target_crops", ["Tomato", "Grape"]))
    dedup_cfg = cfg.get("deduplication", {})
    max_hamming = (
        int(max_hamming_override)
        if max_hamming_override is not None
        else int(dedup_cfg.get("max_hamming_distance", 4))
    )
    kaggle_input_root = Path(cfg.get("kaggle_input_root", "/kaggle/input"))

    pv_cfg = cfg["datasets"]["plantvillage"]
    pd_cfg = cfg["datasets"]["plantdoc"]
    nl_cfg = cfg["datasets"]["non_leaf_ood"]

    pv_root, pv_notes = discover_dataset_root(
        repo_root,
        plantvillage_override or pv_cfg.get("root"),
        preferred_subdirs=pv_cfg.get("preferred_subdirs"),
        kaggle_keywords=("plantvillage", "plant-village", "plant_village"),
        kaggle_input_root=kaggle_input_root,
    )
    pd_root, pd_notes = discover_dataset_root(
        repo_root,
        plantdoc_override or pd_cfg.get("root"),
        preferred_subdirs=pd_cfg.get("preferred_subdirs"),
        kaggle_keywords=("plantdoc", "plant-doc", "plant_doc"),
        kaggle_input_root=kaggle_input_root,
    )
    nl_root, nl_notes = discover_dataset_root(
        repo_root,
        non_leaf_override or nl_cfg.get("root"),
        preferred_subdirs=None,
        kaggle_keywords=(),
        kaggle_input_root=kaggle_input_root,
    )

    datasets_report: dict[str, Any] = {}
    class_dist_rows: list[dict[str, Any]] = []
    duplicate_pairs: list[dict[str, Any]] = []
    duplicate_summary: dict[str, Any] = {}
    pv_partition: dict[str, Any] = {}
    plantdoc_mapping: dict[str, Any] = {}

    # 1. Audit PlantVillage
    if pv_root is not None:
        target_crops_low = {c.strip().lower() for c in target_crops}
        pv_scan = scan_dataset_images(
            pv_root,
            dataset_label="plantvillage",
            compute_hashes=not skip_phash,
            hash_class_predicate=lambda cls: "___" in cls
            and cls.split("___", 1)[0].strip().lower() in target_crops_low,
        )
        pv_partition = partition_plantvillage_classes(
            pv_scan["class_counts"], target_crops=target_crops
        )
        target_class_set = set(pv_partition["target_classes"].keys())

        for cls_name, split_map in sorted(pv_scan["class_counts"].items()):
            role = (
                "target"
                if cls_name in target_class_set
                else ("ood_crop" if cls_name in pv_partition["ood_crop_classes"] else "unrecognized")
            )
            class_dist_rows.append(
                {
                    "dataset": "plantvillage",
                    "role": role,
                    "class_name": cls_name,
                    "split_folder": "all",
                    "count": sum(split_map.values()),
                }
            )

        if not skip_phash:
            target_records = [
                r for r in pv_scan["records"] if r["class_name"] in target_class_set
            ]
            duplicate_pairs = find_near_duplicate_pairs(
                target_records, max_hamming_distance=max_hamming
            )
            duplicate_summary = summarize_duplicate_clusters(duplicate_pairs)

        datasets_report["plantvillage"] = {
            "found": True,
            "resolved_root": str(pv_root),
            "discovery_notes": pv_notes,
            "layout": pv_scan["layout"],
            "total_valid_images": pv_scan["total_valid_images"],
            "total_corrupt_images": pv_scan["total_corrupt_images"],
            "corrupt_files_sample": pv_scan["corrupt_files"][:25],
            "non_image_files_count": pv_scan["non_image_files_count"],
            "top_resolutions": pv_scan["top_resolutions"],
            "color_modes": pv_scan["color_modes"],
            "partition": pv_partition,
            "target_phash_duplicates": duplicate_summary,
            "source_metadata": collect_source_metadata(pv_root),
        }
    else:
        datasets_report["plantvillage"] = {
            "found": False,
            "resolved_root": None,
            "discovery_notes": pv_notes,
            "total_valid_images": 0,
            "source_metadata": {"found": False, "metadata_files": []},
        }

    # 2. Audit PlantDoc
    if pd_root is not None:
        pd_scan = scan_dataset_images(
            pd_root, dataset_label="plantdoc", compute_hashes=False
        )
        for cls_name, split_map in sorted(pd_scan["class_counts"].items()):
            for split_name, cnt in sorted(split_map.items()):
                class_dist_rows.append(
                    {
                        "dataset": "plantdoc",
                        "role": "domain_shift_candidate",
                        "class_name": cls_name,
                        "split_folder": split_name,
                        "count": cnt,
                    }
                )

        pv_target_list = sorted(pv_partition.get("target_classes", {}).keys())
        plantdoc_mapping = map_plantdoc_classes(
            pd_scan["class_counts"],
            pv_target_classes=pv_target_list,
            target_crops=target_crops,
        )

        datasets_report["plantdoc"] = {
            "found": True,
            "resolved_root": str(pd_root),
            "discovery_notes": pd_notes,
            "layout": pd_scan["layout"],
            "total_valid_images": pd_scan["total_valid_images"],
            "total_corrupt_images": pd_scan["total_corrupt_images"],
            "corrupt_files_sample": pd_scan["corrupt_files"][:25],
            "non_image_files_count": pd_scan["non_image_files_count"],
            "top_resolutions": pd_scan["top_resolutions"],
            "color_modes": pd_scan["color_modes"],
            "class_counts": pd_scan["class_counts"],
            "source_metadata": collect_source_metadata(pd_root),
        }
    else:
        datasets_report["plantdoc"] = {
            "found": False,
            "resolved_root": None,
            "discovery_notes": pd_notes,
            "total_valid_images": 0,
            "source_metadata": {"found": False, "metadata_files": []},
        }

    # 3. Audit optional Non-Leaf OOD folder
    if nl_root is not None:
        nl_scan = scan_dataset_images(
            nl_root, dataset_label="non_leaf_ood", compute_hashes=False
        )
        for cls_name, split_map in sorted(nl_scan["class_counts"].items()):
            class_dist_rows.append(
                {
                    "dataset": "non_leaf_ood",
                    "role": "non_leaf_ood",
                    "class_name": cls_name,
                    "split_folder": "all",
                    "count": sum(split_map.values()),
                }
            )
        datasets_report["non_leaf_ood"] = {
            "found": True,
            "resolved_root": str(nl_root),
            "discovery_notes": nl_notes,
            "layout": nl_scan["layout"],
            "total_valid_images": nl_scan["total_valid_images"],
            "total_corrupt_images": nl_scan["total_corrupt_images"],
            "source_metadata": collect_source_metadata(nl_root),
        }
    else:
        datasets_report["non_leaf_ood"] = {
            "found": False,
            "resolved_root": None,
            "discovery_notes": nl_notes,
            "total_valid_images": 0,
            "source_metadata": {"found": False, "metadata_files": []},
        }

    audit_summary = {
        "seed": cfg.get("seed", 42),
        "target_crops": target_crops,
        "max_hamming_distance": max_hamming,
        "datasets": datasets_report,
        "plantdoc_mapping": plantdoc_mapping,
    }

    # Write annotation outputs
    out_cfg = cfg["outputs"]
    audit_json_path = repo_root / out_cfg["audit_json"]
    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    audit_json_path.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    _write_csv(
        repo_root / out_cfg["class_distribution_csv"],
        ["dataset", "role", "class_name", "split_folder", "count"],
        class_dist_rows,
    )
    _write_csv(
        repo_root / out_cfg["phash_duplicates_csv"],
        ["path_a", "class_a", "phash_a", "path_b", "class_b", "phash_b", "hamming_distance", "same_class"],
        duplicate_pairs,
    )
    _write_csv(
        repo_root / out_cfg["plantdoc_mapping_csv"],
        [
            "plantdoc_class",
            "train_count",
            "test_count",
            "total_count",
            "detected_crop",
            "status",
            "mapped_plantvillage_class",
            "match_reason",
        ],
        plantdoc_mapping.get("rows", []),
    )
    _write_sources_markdown(repo_root / out_cfg["sources_markdown"], cfg, audit_summary)

    return audit_summary
