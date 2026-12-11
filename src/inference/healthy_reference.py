"""Experimental comparison to known healthy tomato photos."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

_BASE_MODEL_SHA256 = "4a0501d9a58f8f938842cd8704de13597fe776d5c8fa5ceb6807f79410a65dd1"


@lru_cache(maxsize=2)
def _load_reference(root: Path) -> tuple[np.ndarray, float] | None:
    try:
        with (root / "models/exported/resnet18.onnx").open("rb") as handle:
            if sha256(handle.read()).hexdigest() != _BASE_MODEL_SHA256:
                return None
        with np.load(root / "models/metadata/healthy_tomato_reference.npz", allow_pickle=False) as data:
            bank = data["reference"]
            threshold = float(data["threshold"].item())
        if (
            bank.ndim != 2 or bank.shape[1] != 512 or len(bank) == 0
            or not np.isfinite(bank).all() or not np.allclose(np.linalg.norm(bank, axis=1), 1, atol=1e-5)
            or not -1 <= threshold <= 1
        ):
            return None
        return bank, threshold
    except (OSError, TypeError, ValueError, KeyError):
        return None


def healthy_reference_match(root: Path, feature_map: np.ndarray) -> bool | None:
    """Compare an original-image ResNet-18 feature map with the reference bank."""
    reference = _load_reference(root)
    if reference is None or feature_map is None:
        return None

    bank, threshold = reference
    features = np.asarray(feature_map, dtype=np.float64)
    if features.ndim == 4 and features.shape[0] == 1:
        features = features[0]
    if features.ndim != 3 or features.shape[0] != 512 or not np.isfinite(features).all():
        return None
    embedding = features.mean(axis=(1, 2))
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm <= 0:
        return None
    return bool(np.max(bank @ (embedding / norm)) >= threshold)
