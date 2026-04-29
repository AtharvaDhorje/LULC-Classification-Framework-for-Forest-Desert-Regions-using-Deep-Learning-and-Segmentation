"""Small smoke training script for Sentinel-2 temporal stack -> segmentation.

Usage:
    python train_smoke.py --root dataset --split train --epochs 1 --batch 2

This script is intentionally minimal and intended for quick verification.
"""
import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.unet import UNet48To3
from src.dataset_sentinel2 import Sentinel2Dataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='dataset', help='root dataset folder')
    p.add_argument('--split', default='train')
    p.add_argument('--bands', nargs='+', default=['B02', 'B03', 'B04', 'B08'])
    p.add_argument('--timesteps', type=int, default=12)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--lr', type=float, default=2e-4)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = Sentinel2Dataset(root_dir=args.root, split=args.split, bands=args.bands, num_timesteps=args.timesteps)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0)

    in_ch = len(args.bands) * args.timesteps
    model = UNet48To3(in_channels=in_ch, out_channels=3, base=32).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        count = 0
        for i, sample in enumerate(loader):
            x = sample['x_ms'].to(device)  # shape: (B, C, H, W)
            # If dataset returns (C,H,W) convert
            if x.dim() == 3:
                x = x.unsqueeze(0)
            # If channels first not in batch, ensure float
            x = x.float()

            # fake target if no seg available: zeros
            if 'seg' in sample:
                y = sample['seg'].to(device)
            else:
                # create dummy target with 3 classes (all background)
                b, c, h, w = x.shape
                y = torch.zeros((b, h, w), dtype=torch.long, device=device)

            optim.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()

            total += loss.item()
            count += 1
            if i % 5 == 0:
                print(f'Epoch {epoch+1} iter {i} loss={loss.item():.4f}')

        print(f'Epoch {epoch+1} avg_loss={(total / max(1, count)):.4f}')

    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/smoke_unet.pt')
    print('Saved checkpoint to checkpoints/smoke_unet.pt')


if __name__ == '__main__':
    main()
