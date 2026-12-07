"""CLI entrypoint for Step 2: Dataset Audit (counts, pHash duplicates, PlantDoc mapping)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audit import run_dataset_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit PlantVillage, PlantDoc, and non-leaf OOD datasets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "dataset.yaml",
        help="Path to dataset.yaml configuration file.",
    )
    parser.add_argument(
        "--plantvillage-dir",
        type=str,
        default=None,
        help="Optional override path to PlantVillage directory.",
    )
    parser.add_argument(
        "--plantdoc-dir",
        type=str,
        default=None,
        help="Optional override path to PlantDoc directory.",
    )
    parser.add_argument(
        "--non-leaf-dir",
        type=str,
        default=None,
        help="Optional override path to non-leaf OOD images directory.",
    )
    parser.add_argument(
        "--max-hamming",
        type=int,
        default=None,
        help="Maximum pHash Hamming distance to treat two images as near-duplicates.",
    )
    parser.add_argument(
        "--skip-phash",
        action="store_true",
        help="Skip perceptual hash duplicate computation (faster sanity check).",
    )
    return parser.parse_args()


def print_audit_report(summary: dict) -> None:
    print("=" * 72)
    print("SMART PRECISION SPRAYER - STEP 2 DATASET AUDIT")
    print("=" * 72)

    pv = summary["datasets"]["plantvillage"]
    if not pv["found"]:
        print("\n[PlantVillage] NOT FOUND")
        for note in pv.get("discovery_notes", []):
            print(f"  - {note}")
    else:
        part = pv["partition"]
        print(f"\n[PlantVillage] Root: {pv['resolved_root']} (layout={pv['layout']})")
        print(
            f"  Valid images: {pv['total_valid_images']} | "
            f"Corrupt: {pv['total_corrupt_images']} | "
            f"Non-image files: {pv['non_image_files_count']}"
        )
        print(
            f"  Target crops ({', '.join(summary['target_crops'])}): "
            f"{len(part['target_classes'])} classes, {part['target_total_images']} images"
        )
        for cls_name, cnt in part["target_classes"].items():
            print(f"    - {cls_name}: {cnt}")
        print(
            f"  OOD crop classes: {len(part['ood_crop_classes'])} classes "
            f"({len(part['ood_crops_seen'])} crops: {', '.join(part['ood_crops_seen'])}), "
            f"{part['ood_total_images']} images"
        )
        if part["unrecognized_classes"]:
            print(f"  Unrecognized folders: {part['unrecognized_classes']}")
        dups = pv.get("target_phash_duplicates", {})
        if dups:
            print(
                f"  Target pHash near-duplicates (Hamming <= {summary['max_hamming_distance']}): "
                f"{dups.get('total_pairs', 0)} pairs "
                f"(exact={dups.get('exact_pairs', 0)}, within_class={dups.get('within_class_pairs', 0)}, "
                f"cross_class={dups.get('cross_class_pairs', 0)}, "
                f"clusters={dups.get('num_clusters', 0)}, "
                f"est_redundant={dups.get('redundant_images_estimate', 0)})"
            )

    pd_info = summary["datasets"]["plantdoc"]
    if not pd_info["found"]:
        print("\n[PlantDoc] NOT FOUND")
        for note in pd_info.get("discovery_notes", []):
            print(f"  - {note}")
    else:
        print(f"\n[PlantDoc] Root: {pd_info['resolved_root']} (layout={pd_info['layout']})")
        print(
            f"  Valid images: {pd_info['total_valid_images']} | "
            f"Corrupt: {pd_info['total_corrupt_images']}"
        )
        mapping = summary.get("plantdoc_mapping", {})
        if mapping:
            print(f"  Coverage note: {mapping.get('coverage_note')}")
            print("  Class mapping:")
            for row in mapping.get("rows", []):
                target = row["mapped_plantvillage_class"] or "DROPPED/UNMAPPED"
                print(
                    f"    - {row['plantdoc_class']} (total={row['total_count']}, "
                    f"train={row['train_count']}, test={row['test_count']}) -> "
                    f"[{row['status']}] {target}"
                )

    nl = summary["datasets"]["non_leaf_ood"]
    if not nl["found"]:
        print("\n[Non-leaf OOD] NOT FOUND (optional at audit stage; needed by Step 6)")
    else:
        print(
            f"\n[Non-leaf OOD] Root: {nl['resolved_root']} | "
            f"Valid images: {nl['total_valid_images']} | Corrupt: {nl['total_corrupt_images']}"
        )

    print("\nSaved audit reports under data/annotations/:")
    print("  - data/annotations/dataset_audit.json")
    print("  - data/annotations/class_distribution.csv")
    print("  - data/annotations/phash_duplicates.csv")
    print("  - data/annotations/plantdoc_mapping.csv")
    print("  - data/annotations/dataset_sources.md")
    print("=" * 72)


def main() -> int:
    args = parse_args()
    summary = run_dataset_audit(
        config_path=args.config.resolve(),
        plantvillage_override=args.plantvillage_dir,
        plantdoc_override=args.plantdoc_dir,
        non_leaf_override=args.non_leaf_dir,
        max_hamming_override=args.max_hamming,
        skip_phash=args.skip_phash,
    )
    print_audit_report(summary)

    pv_found = summary["datasets"]["plantvillage"]["found"]
    pd_found = summary["datasets"]["plantdoc"]["found"]
    if not pv_found and not pd_found:
        print(
            "\nNo datasets were found on disk yet. Place datasets under data/raw/ "
            "or pass --plantvillage-dir / --plantdoc-dir (or run on Kaggle with "
            "PlantVillage and PlantDoc attached)."
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
