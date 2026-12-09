"""Pre-classifier crop identification & bare-soil gate package."""

from src.crop_gate.identify import CropGateClassifier, CropResult, estimate_foliar_green_pct

__all__ = ["CropGateClassifier", "CropResult", "estimate_foliar_green_pct"]
