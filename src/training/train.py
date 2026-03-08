from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data.dataset import OilSpillGeoTIFFDataset, RandomFlipRotate
from src.models.unet import build_unet
from src.training.metrics import dice_coefficient, iou_score


@dataclass
class TrainConfig:
    data_root: str = "data/raw"
    batch_size: int = 4
    num_epochs: int = 20
    learning_rate: float = 1e-4
    val_split: float = 0.2
    num_workers: int = 2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path: str = "checkpoints/unet_oilspill.pt"


def make_dataloaders(cfg: TrainConfig) -> tuple[DataLoader, Optional[DataLoader]]:
    dataset = OilSpillGeoTIFFDataset(
        root=cfg.data_root,
        transform=RandomFlipRotate(),
        mask_as_long=False,
    )
    if len(dataset) == 0:
        raise RuntimeError(
            f"No samples found in {cfg.data_root}. "
            "Expected subfolders 'images/' and 'masks/' with GeoTIFF files."
        )

    val_loader: Optional[DataLoader] = None
    if 0.0 < cfg.val_split < 1.0 and len(dataset) > 1:
        val_size = int(len(dataset) * cfg.val_split)
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )
    else:
        train_loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
        )

    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float, float]:
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0

    pbar = tqdm(loader, desc="Train", leave=False)
    for batch in pbar:
        images = batch.image.to(device)
        masks = batch.mask.to(device)

        optimizer.zero_grad()
        logits = model(images)

        # For binary segmentation: output (N,1,H,W) logits -> sigmoid + BCE
        probs = torch.sigmoid(logits)
        loss = criterion(probs, masks)

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            dice = dice_coefficient(probs, masks)
            iou = iou_score(probs, masks)

        running_loss += loss.item()
        running_dice += dice.item()
        running_iou += iou.item()

        pbar.set_postfix(
            loss=running_loss / (pbar.n or 1),
            dice=running_dice / (pbar.n or 1),
            iou=running_iou / (pbar.n or 1),
        )

    num_batches = len(loader)
    return (
        running_loss / num_batches,
        running_dice / num_batches,
        running_iou / num_batches,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0

    with torch.no_grad():
        pbar = tqdm(loader, desc="Val", leave=False)
        for batch in pbar:
            images = batch.image.to(device)
            masks = batch.mask.to(device)

            logits = model(images)
            probs = torch.sigmoid(logits)
            loss = criterion(probs, masks)

            dice = dice_coefficient(probs, masks)
            iou = iou_score(probs, masks)

            running_loss += loss.item()
            running_dice += dice.item()
            running_iou += iou.item()

            pbar.set_postfix(
                loss=running_loss / (pbar.n or 1),
                dice=running_dice / (pbar.n or 1),
                iou=running_iou / (pbar.n or 1),
            )

    num_batches = len(loader)
    return (
        running_loss / num_batches,
        running_dice / num_batches,
        running_iou / num_batches,
    )


def run_training(cfg: TrainConfig) -> None:
    device = cfg.device
    train_loader, val_loader = make_dataloaders(cfg)

    # Infer number of channels from a single batch
    sample_batch = next(iter(train_loader))
    in_channels = sample_batch.image.shape[1]

    model = build_unet(in_channels=in_channels, num_classes=1)
    model.to(device)

    # Binary segmentation: BCE loss on probabilities
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    best_val_dice = 0.0

    for epoch in range(1, cfg.num_epochs + 1):
        print(f"Epoch {epoch}/{cfg.num_epochs}")
        train_loss, train_dice, train_iou = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        print(
            f"Train - loss: {train_loss:.4f}, dice: {train_dice:.4f}, iou: {train_iou:.4f}"
        )

        if val_loader is not None:
            val_loss, val_dice, val_iou = evaluate(
                model, val_loader, criterion, device
            )
            print(
                f"Val   - loss: {val_loss:.4f}, dice: {val_dice:.4f}, iou: {val_iou:.4f}"
            )

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                print(
                    f"New best Dice {best_val_dice:.4f}. Saving checkpoint to {cfg.checkpoint_path}"
                )
                _save_checkpoint(model, cfg.checkpoint_path)
        else:
            # No separate validation set; save last epoch
            _save_checkpoint(model, cfg.checkpoint_path)


def _save_checkpoint(model: nn.Module, path: str) -> None:
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


if __name__ == "__main__":
    config = TrainConfig()
    run_training(config)

