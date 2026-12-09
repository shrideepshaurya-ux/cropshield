"""Dataset loaders for PlantVillage split.json, PlantDoc shift, and OOD evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from src.data.audit import (
    discover_dataset_root,
    load_dataset_config,
    map_plantdoc_classes,
    partition_plantvillage_classes,
    scan_dataset_images,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_split_json(split_json_path: Path) -> dict[str, Any]:
    """Load split.json generated in Step 3."""
    with split_json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "splits" not in payload or "metadata" not in payload:
        raise ValueError(f"Invalid split.json structure at {split_json_path}")
    return payload


def build_eval_transforms(image_size: int = 224):
    """Build deterministic preprocessing transform matching ImageNet normalization."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class SyntheticFieldBackgroundAugment:
    """Blend studio leaf foreground onto randomized outdoor earth/foliage textures during Colab training.

    Strictly operates on PlantVillage training images to mitigate lab-to-field background shift
    without touching external field datasets (PlantDoc).
    """

    def __init__(self, p: float = 0.65, seed: int = 42) -> None:
        self.p = float(p)
        import random
        self._rng = random.Random(seed)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self._rng.random() > self.p:
            return img
        import numpy as np
        from src.severity.field_preprocess import isolate_leaf_foreground

        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        _iso, mask, info = isolate_leaf_foreground(rgb, crop_to_leaf=False)
        if not info.get("applied", False):
            return img

        h, w = rgb.shape[:2]
        # Generate coarse synthetic natural background texture (earth/sky/foliage noise)
        bg = np.zeros((h, w, 3), dtype=np.float32)
        base_r = self._rng.uniform(45, 135)
        base_g = self._rng.uniform(45, 125)
        base_b = self._rng.uniform(35, 110)
        bg[:, :, 0] = base_r
        bg[:, :, 1] = base_g
        bg[:, :, 2] = base_b
        grid = np.random.default_rng(self._rng.randint(0, 1_000_000)).normal(0.0, 26.0, size=(max(8, h // 8), max(8, w // 8), 3)).astype(np.float32)
        import cv2
        tex = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        bg = np.clip(bg + tex, 0, 255).astype(np.uint8)

        fg = mask > 0
        out = bg
        out[fg] = rgb[fg]
        return Image.fromarray(out, mode="RGB")


def build_train_transforms(image_size: int = 224, domain_randomize: bool = False):
    """Build training augmentations preserving leaf semantics (+ optional outdoor bg randomization)."""
    from torchvision import transforms

    ops = []
    if domain_randomize:
        ops.append(SyntheticFieldBackgroundAugment(p=0.65))
    ops.extend(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75 if domain_randomize else 0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=25 if domain_randomize else 20),
            transforms.ColorJitter(brightness=0.22 if domain_randomize else 0.15, contrast=0.22 if domain_randomize else 0.15, saturation=0.15 if domain_randomize else 0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class SplitImageDataset:
    """PyTorch Dataset backed by split.json relative paths."""

    def __init__(
        self,
        root_dir: Path,
        records: list[dict[str, Any]],
        transform: Any = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Any, int, str]:
        rec = self.records[index]
        img_path = self.root_dir / rec["relative_path"]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb) if self.transform is not None else rgb
        return tensor, int(rec["label"]), rec["relative_path"]


def build_plantdoc_eval_records(
    dataset_config_path: Path,
    class_to_idx: dict[str, int],
    plantdoc_override: str | None = None,
    split_filter: str | None = None,
) -> tuple[Path | None, list[dict[str, Any]], dict[str, Any]]:
    """Build evaluation records from matching PlantDoc classes (never used for training)."""
    cfg = load_dataset_config(dataset_config_path)
    repo_root = dataset_config_path.resolve().parents[1]
    pd_cfg = cfg["datasets"]["plantdoc"]
    pd_root, _ = discover_dataset_root(
        repo_root,
        plantdoc_override or pd_cfg.get("root"),
        preferred_subdirs=pd_cfg.get("preferred_subdirs"),
        kaggle_keywords=("plantdoc", "plant-doc", "plant_doc"),
        kaggle_input_root=Path(cfg.get("kaggle_input_root", "/kaggle/input")),
    )
    if pd_root is None:
        return None, [], {"found": False}

    scan = scan_dataset_images(pd_root, dataset_label="plantdoc", compute_hashes=False)
    mapping = map_plantdoc_classes(
        scan["class_counts"],
        pv_target_classes=sorted(class_to_idx.keys()),
        target_crops=list(cfg.get("target_crops", ["Tomato", "Grape"])),
    )
    class_map = {
        r["plantdoc_class"]: r["mapped_plantvillage_class"]
        for r in mapping["rows"]
        if r["status"] == "MATCHED"
    }

    records: list[dict[str, Any]] = []
    for rec in scan["records"]:
        if split_filter and rec["split_folder"] != split_filter:
            continue
        mapped_pv = class_map.get(rec["class_name"])
        if mapped_pv and mapped_pv in class_to_idx:
            records.append(
                {
                    "relative_path": rec["relative_path"],
                    "plantdoc_class": rec["class_name"],
                    "class_name": mapped_pv,
                    "split_folder": rec["split_folder"],
                    "label": int(class_to_idx[mapped_pv]),
                }
            )
    return pd_root, records, mapping


def build_ood_crop_records(
    dataset_config_path: Path,
    plantvillage_override: str | None = None,
    max_samples: int = 2000,
    seed: int = 42,
) -> tuple[Path | None, list[dict[str, Any]]]:
    """Sample deterministic non-target PlantVillage crop records for OOD testing."""
    import random

    cfg = load_dataset_config(dataset_config_path)
    repo_root = dataset_config_path.resolve().parents[1]
    pv_cfg = cfg["datasets"]["plantvillage"]
    pv_root, _ = discover_dataset_root(
        repo_root,
        plantvillage_override or pv_cfg.get("root"),
        preferred_subdirs=pv_cfg.get("preferred_subdirs"),
        kaggle_keywords=("plantvillage", "plant-village", "plant_village"),
        kaggle_input_root=Path(cfg.get("kaggle_input_root", "/kaggle/input")),
    )
    if pv_root is None:
        return None, []

    target_crops = list(cfg.get("target_crops", ["Tomato", "Grape"]))
    target_set = {c.strip().lower() for c in target_crops}
    ood_folders = {
        p.name
        for p in pv_root.iterdir()
        if p.is_dir()
        and "___" in p.name
        and p.name.split("___", 1)[0].strip().lower() not in target_set
    }
    scan = scan_dataset_images(
        pv_root, dataset_label="plantvillage_ood", compute_hashes=False, allowed_classes=ood_folders
    )
    records = [
        {
            "relative_path": r["relative_path"],
            "class_name": r["class_name"],
            "label": -1,
        }
        for r in scan["records"]
    ]
    rng = random.Random(seed)
    rng.shuffle(records)
    if max_samples and len(records) > max_samples:
        records = records[:max_samples]
    return pv_root, records
