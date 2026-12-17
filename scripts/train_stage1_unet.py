"""Train Stage 1: U-Net Tree Canopy Segmentation on the Zenodo Urban Tree Canopy dataset."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import CANOPY_DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, PipelineConfig
from src.data.canopy_dataset import UrbanTreeCanopyDataset, discover_canopy_samples, split_dataset
from src.models.unet import SpatioTemporalUNet, bce_dice_loss


def compute_iou_dice(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    preds = (torch.sigmoid(logits) >= 0.5).float()
    inter = (preds * targets).sum().item()
    union = ((preds + targets) >= 1.0).float().sum().item()
    denom = preds.sum().item() + targets.sum().item()
    iou = inter / max(union, 1e-6)
    dice = (2.0 * inter) / max(denom, 1e-6)
    return iou, dice


def train(args: argparse.Namespace) -> None:
    cfg = PipelineConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Stage 1 U-Net] Device: {device}")

    samples = discover_canopy_samples(Path(args.data_dir))
    train_s, val_s, test_s = split_dataset(samples, seed=cfg.seed)
    print(f"[Stage 1 U-Net] Samples -> train: {len(train_s)}, val: {len(val_s)}, test: {len(test_s)}")

    train_ds = UrbanTreeCanopyDataset(train_s, tile_size=cfg.tile_size, sigma=cfg.gaussian_sigma, augment=True)
    val_ds = UrbanTreeCanopyDataset(val_s, tile_size=cfg.tile_size, sigma=cfg.gaussian_sigma, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = SpatioTemporalUNet(in_channels=3, out_channels=1, base_channels=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    history = []

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            masks = batch["canopy_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = bce_dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        scheduler.step()
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        ious, dices = [], []
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                masks = batch["canopy_mask"].to(device)
                logits = model(imgs)
                val_loss += bce_dice_loss(logits, masks).item() * imgs.size(0)
                iou, dice = compute_iou_dice(logits, masks)
                ious.append(iou)
                dices.append(dice)
        val_loss /= len(val_ds)
        mean_iou = float(np.mean(ious))
        mean_dice = float(np.mean(dices))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_iou": round(mean_iou, 4),
                "val_dice": round(mean_dice, 4),
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_IoU={mean_iou:.4f} val_Dice={mean_dice:.4f}"
        )

        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(
                {
                    "epoch": epoch,
                    "val_dice": best_dice,
                    "val_iou": mean_iou,
                    "model_state_dict": model.state_dict(),
                },
                CHECKPOINT_DIR / "stage1_unet.pt",
            )

    elapsed = time.time() - t0
    (OUTPUT_DIR / "stage1_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Stage 1 U-Net] Finished in {elapsed:.1f}s | Best Val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 1 Canopy Segmentation U-Net")
    parser.add_argument("--data-dir", type=str, default=str(CANOPY_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())
