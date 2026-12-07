"""Step 4 CLI entrypoint: Fine-tune ResNet18 & MobileNetV3-small and compare on val."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.backbones import SUPPORTED_BACKBONES
from src.models.trainer import train_backbone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage fine-tuning on PlantVillage.")
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=REPO_ROOT / "configs" / "dataset.yaml",
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=REPO_ROOT / "configs" / "training.yaml",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list(SUPPORTED_BACKBONES),
        choices=list(SUPPORTED_BACKBONES),
    )
    parser.add_argument("--plantvillage-dir", type=str, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = []
    for name in args.backbones:
        res = train_backbone(
            backbone_name=name,
            dataset_config_path=args.dataset_config.resolve(),
            training_config_path=args.training_config.resolve(),
            plantvillage_override=args.plantvillage_dir,
            pretrained=not args.no_pretrained,
            stage1_epochs_override=args.stage1_epochs,
            stage2_epochs_override=args.stage2_epochs,
        )
        results.append(res)

    results_sorted = sorted(results, key=lambda r: r["best_val_macro_f1"], reverse=True)
    comparison = {
        "selection_criterion": "best_val_macro_f1",
        "selected_backbone": results_sorted[0]["backbone"] if results_sorted else None,
        "models": [
            {
                "backbone": r["backbone"],
                "best_val_macro_f1": r["best_val_macro_f1"],
                "best_val_accuracy": r["best_val_accuracy"],
                "checkpoint_size_mb": r["checkpoint_size_mb"],
                "training_seconds": r["training_seconds"],
                "checkpoint_path": r["checkpoint_path"],
            }
            for r in results_sorted
        ],
    }
    out_path = REPO_ROOT / "models" / "metadata" / "val_model_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("=" * 72)
    print("VALIDATION MODEL COMPARISON")
    for row in comparison["models"]:
        print(
            f"  - {row['backbone']:20s} | val_macro_f1={row['best_val_macro_f1']:.4f} | "
            f"val_acc={row['best_val_accuracy']:.4f} | size={row['checkpoint_size_mb']} MB"
        )
    print(f"Selected best backbone: {comparison['selected_backbone']}")
    print(f"Saved: {out_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
