"""Step 4: Two-stage fine-tuning trainer selecting best checkpoint by val macro-F1."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.data.audit import discover_dataset_root, load_dataset_config, resolve_repo_root
from src.models.backbones import PlantDiseaseClassifier
from src.models.dataset import (
    SplitImageDataset,
    build_eval_transforms,
    build_train_transforms,
    load_split_json,
)


def set_global_seed(seed: int = 42) -> None:
    """Fix RNG seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []
    all_logits: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels, _paths in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * len(labels)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            all_logits.append(logits.cpu().numpy())

    n = max(len(all_targets), 1)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return {
        "loss": total_loss / n,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "logits": np.concatenate(all_logits, axis=0) if all_logits else np.empty((0,)),
        "labels": np.array(all_targets, dtype=np.int64),
    }


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Any = None,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels, _paths in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * len(labels)
        total_samples += len(labels)

    return total_loss / max(total_samples, 1)


def train_backbone(
    backbone_name: str,
    dataset_config_path: Path,
    training_config_path: Path,
    plantvillage_override: str | None = None,
    pretrained: bool | None = None,
    stage1_epochs_override: int | None = None,
    stage2_epochs_override: int | None = None,
) -> dict[str, Any]:
    """Run two-stage fine-tuning for one backbone and save best val macro-F1 checkpoint."""
    repo_root = resolve_repo_root(dataset_config_path)
    ds_cfg = load_dataset_config(dataset_config_path)
    with training_config_path.open("r", encoding="utf-8") as handle:
        tr_cfg = yaml.safe_load(handle)

    seed = int(tr_cfg.get("seed", ds_cfg.get("seed", 42)))
    set_global_seed(seed)

    split_payload = load_split_json(repo_root / ds_cfg["outputs"]["split_json"])
    classes = list(split_payload["metadata"]["classes"])
    num_classes = len(classes)

    pv_cfg = ds_cfg["datasets"]["plantvillage"]
    pv_root, _ = discover_dataset_root(
        repo_root,
        plantvillage_override or pv_cfg.get("root"),
        preferred_subdirs=pv_cfg.get("preferred_subdirs"),
        kaggle_keywords=("plantvillage", "plant-village", "plant_village"),
        kaggle_input_root=Path(ds_cfg.get("kaggle_input_root", "/kaggle/input")),
    )
    if pv_root is None:
        raise FileNotFoundError("PlantVillage dataset directory not found.")

    image_size = int(tr_cfg.get("image_size", 224))
    batch_size = int(tr_cfg.get("batch_size", 32))
    num_workers = int(tr_cfg.get("num_workers", 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = SplitImageDataset(
        pv_root, split_payload["splits"]["train"], transform=build_train_transforms(image_size)
    )
    val_ds = SplitImageDataset(
        pv_root, split_payload["splits"]["val"], transform=build_eval_transforms(image_size)
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    use_pretrained = True if pretrained is None else pretrained
    model = PlantDiseaseClassifier(
        backbone_name=backbone_name, num_classes=num_classes, pretrained=use_pretrained
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    ft_cfg = tr_cfg["two_stage_finetuning"]
    s1_epochs = int(stage1_epochs_override if stage1_epochs_override is not None else ft_cfg["stage1_head_epochs"])
    s2_epochs = int(stage2_epochs_override if stage2_epochs_override is not None else ft_cfg["stage2_full_epochs"])
    s1_lr = float(ft_cfg["stage1_lr"])
    s2_lr = float(ft_cfg["stage2_lr"])
    weight_decay = float(ft_cfg["weight_decay"])

    ckpt_dir = repo_root / tr_cfg["paths"]["checkpoints_dir"]
    meta_dir = repo_root / tr_cfg["paths"]["metadata_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"{backbone_name}_best.pt"

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_acc = 0.0
    t_start = time.time()

    # Stage 1: Head only
    model.set_backbone_trainable(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=s1_lr, weight_decay=weight_decay
    )
    for epoch in range(1, s1_epochs + 1):
        tr_loss = _train_epoch(model, train_loader, optimizer, criterion, device, scaler=scaler)
        val_res = _evaluate_loader(model, val_loader, criterion, device)
        row = {
            "stage": 1,
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_res["loss"],
            "val_accuracy": val_res["accuracy"],
            "val_macro_f1": val_res["macro_f1"],
        }
        history.append(row)
        print(
            f"[{backbone_name}][S1 E{epoch}/{s1_epochs}] "
            f"train_loss={tr_loss:.4f} val_loss={val_res['loss']:.4f} "
            f"val_acc={val_res['accuracy']:.4f} val_macro_f1={val_res['macro_f1']:.4f}",
            flush=True,
        )
        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_val_acc = val_res["accuracy"]
            torch.save(
                {
                    "backbone_name": backbone_name,
                    "classes": classes,
                    "image_size": image_size,
                    "seed": seed,
                    "best_val_macro_f1": best_val_f1,
                    "best_val_accuracy": best_val_acc,
                    "state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )

    # Stage 2: Full fine-tuning
    model.set_backbone_trainable(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=s2_lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(s2_epochs, 1))
    for epoch in range(1, s2_epochs + 1):
        tr_loss = _train_epoch(model, train_loader, optimizer, criterion, device, scaler=scaler)
        scheduler.step()
        val_res = _evaluate_loader(model, val_loader, criterion, device)
        row = {
            "stage": 2,
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_res["loss"],
            "val_accuracy": val_res["accuracy"],
            "val_macro_f1": val_res["macro_f1"],
        }
        history.append(row)
        print(
            f"[{backbone_name}][S2 E{epoch}/{s2_epochs}] "
            f"train_loss={tr_loss:.4f} val_loss={val_res['loss']:.4f} "
            f"val_acc={val_res['accuracy']:.4f} val_macro_f1={val_res['macro_f1']:.4f}",
            flush=True,
        )
        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_val_acc = val_res["accuracy"]
            torch.save(
                {
                    "backbone_name": backbone_name,
                    "classes": classes,
                    "image_size": image_size,
                    "seed": seed,
                    "best_val_macro_f1": best_val_f1,
                    "best_val_accuracy": best_val_acc,
                    "state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )

    elapsed_sec = time.time() - t_start
    ckpt_size_mb = best_ckpt_path.stat().st_size / (1024.0 * 1024.0) if best_ckpt_path.is_file() else 0.0

    summary = {
        "backbone": backbone_name,
        "device": str(device),
        "seed": seed,
        "best_val_macro_f1": best_val_f1,
        "best_val_accuracy": best_val_acc,
        "checkpoint_path": str(best_ckpt_path.relative_to(repo_root).as_posix()),
        "checkpoint_size_mb": round(ckpt_size_mb, 3),
        "training_seconds": round(elapsed_sec, 2),
        "history": history,
    }
    history_path = meta_dir / f"{backbone_name}_history.json"
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def adapt_batchnorm_stats(
    model: nn.Module,
    unlabeled_loader: DataLoader,
    device: torch.device,
    max_batches: int = 20,
) -> None:
    """Unsupervised Adaptive Batch Normalization (AdaBN) pass on unlabeled target domain images."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.momentum = None
            m.train()
    model.to(device)
    with torch.no_grad():
        for step, batch in enumerate(unlabeled_loader):
            images = batch[0].to(device)
            _ = model(images)
            if step + 1 >= max_batches:
                break
    model.eval()
