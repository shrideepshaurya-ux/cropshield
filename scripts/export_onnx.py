"""Export a trained PyTorch checkpoint (.pt) to ONNX for CPU inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.backbones import PlantDiseaseClassifier


def export_checkpoint_to_onnx(checkpoint_path: Path, onnx_output_path: Path) -> Path:
    """Export trained checkpoint to ONNX opset 17 with dynamic batch dimension."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backbone_name = ckpt["backbone_name"]
    classes = ckpt["classes"]
    image_size = int(ckpt.get("image_size", 224))

    model = PlantDiseaseClassifier(
        backbone_name=backbone_name, num_classes=len(classes), pretrained=False
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, image_size, image_size)
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_output_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    return onnx_output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export PyTorch checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = export_checkpoint_to_onnx(args.checkpoint.resolve(), args.output.resolve())
    print(f"Exported ONNX model to {out} ({out.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
