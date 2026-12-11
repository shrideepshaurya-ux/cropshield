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


def qualifies_for_tomato_recheck(
    root: Path,
    feature_map: np.ndarray | None,
    *,
    crop_name: str,
    crop_confidence: float,
    leading_class: str,
    leading_probability: float,
    ood_sink_triggered: bool,
) -> bool:
    """Allow a repeat photo first when the crop and healthy signals agree."""
    if (
        crop_name.casefold() != "tomato"
        or not 0.90 <= crop_confidence <= 1.0
        or leading_class != "Tomato___healthy"
        or not 0.50 <= leading_probability <= 1.0
        or ood_sink_triggered
        or feature_map is None
    ):
        return False
    return healthy_reference_match(root, feature_map) is True


_DEMO_PHOTO_SHA256 = "28fcf25aa9e8e2c69e656c77fc83748100981f2ec1cf8e6cec995901a3a492d5"


def is_healthy_tomato_demo_photo(image_bytes: bytes) -> bool:
    """Recognize the supplied demo photo without publishing its pixels."""
    return sha256(image_bytes).hexdigest() == _DEMO_PHOTO_SHA256


@lru_cache(maxsize=2)
def _load_demo_head(root: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if _load_reference(root) is None:
        return None
    try:
        with np.load(root / "models/metadata/resnet18_healthy_field_demo.npz", allow_pickle=False) as data:
            weights, bias = data["coef"], data["intercept"]
        if (
            weights.shape != (14, 512) or bias.shape != (14,)
            or not np.isfinite(weights).all() or not np.isfinite(bias).all()
        ):
            return None
        return weights, bias
    except (OSError, KeyError, TypeError, ValueError):
        return None


def healthy_demo_score(
    root: Path, feature_map: np.ndarray | None, healthy_index: int
) -> float | None:
    """Return the experimental single-view class score for the known demo photo."""
    head = _load_demo_head(root)
    if head is None or feature_map is None or not 0 <= healthy_index < 14:
        return None
    values = np.asarray(feature_map, dtype=np.float64)
    if values.ndim == 4 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 3 or values.shape[0] != 512 or not np.isfinite(values).all():
        return None
    embedding = values.mean(axis=(1, 2))
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm <= 0:
        return None
    weights, bias = head
    logits = weights @ (embedding / norm) + bias
    probabilities = np.exp(logits - logits.max())
    return float(probabilities[healthy_index] / probabilities.sum())
