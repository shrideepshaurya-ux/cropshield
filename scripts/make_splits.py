"""CLI entrypoint for Step 3: Build leakage-checked 70/10/10/10 split.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.split import SPLIT_ORDER, build_and_save_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deduplicated, leaf-grouped, stratified split.json."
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
    return parser.parse_args()


def print_split_summary(payload: dict) -> None:
    meta = payload["metadata"]
    dedup = meta["deduplication"]
    counts = meta["counts_by_split"]
    total = dedup["retained_target_images"]

    print("=" * 78)
    print("SMART PRECISION SPRAYER - STEP 3 STRATIFIED SPLIT & LEAKAGE GATE")
    print("=" * 78)
    print(f"Seed: {meta['seed']}")
    print(
        f"Deduplication: {dedup['original_target_images']} original -> "
        f"removed {dedup['removed_within_class_duplicates']} within-class duplicates -> "
        f"{total} retained"
    )
    print(
        f"Leaf grouping: leaf-map used={dedup['leaf_map_used']} | "
        f"unique groups={dedup['unique_leaf_groups_retained']}"
    )
    print("Split totals:")
    for s in SPLIT_ORDER:
        pct = 100.0 * counts[s] / max(total, 1)
        print(f"  - {s:12s}: {counts[s]:5d} ({pct:5.2f}%)")

    print("\nPer-class split counts:")
    header = f"  {'Class':45s} {'train':>6s} {'val':>6s} {'cal':>6s} {'test':>6s} {'total':>6s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cls, row in meta["per_class_counts"].items():
        cls_total = sum(row.values())
        print(
            f"  {cls:45s} {row['train']:6d} {row['val']:6d} "
            f"{row['calibration']:6d} {row['test']:6d} {cls_total:6d}"
        )

    print(f"\nLeakage gate checks: {meta['leakage_checks']}")
    print("Saved split file: data/splits/split.json")
    print("=" * 78)


def main() -> int:
    args = parse_args()
    payload = build_and_save_splits(
        config_path=args.config.resolve(),
        plantvillage_override=args.plantvillage_dir,
    )
    print_split_summary(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
