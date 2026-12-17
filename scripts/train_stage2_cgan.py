"""Train Stage 2: Conditional GAN (Pix2Pix) for Individual Tree Localization.

Follows exact paper hyperparameters (Page 6):
  - Objective: L_total = L_GAN + 100 * L_L1
  - Optimizer: Adam(lr=2e-4, beta1=0.5, beta2=0.999)
  - Generator: U-Net with Dropout in decoding path, Tanh output
  - Discriminator: PatchGAN on Concat(X, Y)
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import CANOPY_DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, PipelineConfig
from src.data.canopy_dataset import UrbanTreeCanopyDataset, discover_canopy_samples, parse_yolo_boxes, split_dataset
from src.metrics import compute_dataset_metrics, match_tree_points
from src.models.cgan import (
    CGANLoss,
    PatchGANDiscriminator,
    TreeLocalizationGenerator,
    init_weights_normal,
)
from src.models.postprocess import extract_tree_peaks


def train(args: argparse.Namespace) -> None:
    cfg = PipelineConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Stage 2 cGAN] Device: {device}")

    samples = discover_canopy_samples(Path(args.data_dir))
    train_s, val_s, test_s = split_dataset(samples, seed=cfg.seed)
    print(f"[Stage 2 cGAN] Samples -> train: {len(train_s)}, val: {len(val_s)}, test: {len(test_s)}")

    train_ds = UrbanTreeCanopyDataset(train_s, tile_size=cfg.tile_size, sigma=cfg.gaussian_sigma, augment=True)
    val_ds = UrbanTreeCanopyDataset(val_s, tile_size=cfg.tile_size, sigma=cfg.gaussian_sigma, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    gen = TreeLocalizationGenerator(in_channels=4, out_channels=1, base_channels=64, dropout=0.5).to(device)
    disc = PatchGANDiscriminator(in_channels=5, base_channels=64).to(device)
    gen.apply(init_weights_normal)
    disc.apply(init_weights_normal)

    criterion = CGANLoss(lambda_l1=cfg.lambda_l1, peak_weight=4.0)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        gen.train()
        disc.train()
        g_losses, d_losses, l1_losses = [], [], []

        for batch in train_loader:
            rgb = batch["image"].to(device) * 2.0 - 1.0          # [-1, 1]
            mask = batch["canopy_mask"].to(device) * 2.0 - 1.0   # [-1, 1]
            real_y = batch["gaussian_map"].to(device) * 2.0 - 1.0  # [-1, 1]
            x = torch.cat([rgb, mask], dim=1)

            # 1) Update Discriminator D
            opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_y_det = gen(x)
            real_logits = disc(x, real_y)
            fake_logits = disc(x, fake_y_det)
            loss_d = criterion.discriminator_loss(real_logits, fake_logits)
            loss_d.backward()
            opt_d.step()

            # 2) Update Generator G
            opt_g.zero_grad(set_to_none=True)
            fake_y = gen(x)
            fake_logits_g = disc(x, fake_y)
            loss_g, loss_gan, loss_l1 = criterion.generator_loss(fake_logits_g, fake_y, real_y)
            loss_g.backward()
            opt_g.step()

            g_losses.append(loss_g.item())
            d_losses.append(loss_d.item())
            l1_losses.append(loss_l1.item())

        # Validation on held-out val split
        gen.eval()
        tile_results = []
        with torch.no_grad():
            for idx, (img_path, txt_path) in enumerate(val_s):
                item = val_ds[idx]
                rgb = item["image"].unsqueeze(0).to(device) * 2.0 - 1.0
                mask = item["canopy_mask"].unsqueeze(0).to(device) * 2.0 - 1.0
                x = torch.cat([rgb, mask], dim=1)
                pred_map = gen.predict_prob(x)[0, 0].cpu().numpy()
                gt_pts, _ = parse_yolo_boxes(txt_path, cfg.tile_size)
                peaks = extract_tree_peaks(
                    pred_map,
                    threshold=cfg.peak_threshold,
                    min_distance=cfg.peak_min_distance,
                    canopy_mask=item["canopy_mask"][0].numpy(),
                )
                pred_pts = [(p["x"], p["y"]) for p in peaks]
                tile_results.append(match_tree_points(pred_pts, gt_pts, match_radius_px=cfg.match_radius_px))

        metrics = compute_dataset_metrics(tile_results, mpp=cfg.default_mpp)
        row = {
            "epoch": epoch,
            "g_loss": round(float(np.mean(g_losses)), 4),
            "d_loss": round(float(np.mean(d_losses)), 4),
            "l1_loss": round(float(np.mean(l1_losses)), 4),
            "val_f1": metrics["f1"],
            "val_count_acc": metrics["count_accuracy"],
            "val_recall": metrics["recall"],
            "val_precision": metrics["precision"],
            "val_disp_px": metrics["mean_displacement_px"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | G={row['g_loss']:.3f} D={row['d_loss']:.3f} L1={row['l1_loss']:.4f} | "
            f"F1={metrics['f1']:.4f} CountAcc={metrics['count_accuracy']:.4f} "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} Disp={metrics['mean_displacement_px']:.2f}px"
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(
                {
                    "epoch": epoch,
                    "val_metrics": metrics,
                    "generator_state_dict": gen.state_dict(),
                    "discriminator_state_dict": disc.state_dict(),
                },
                CHECKPOINT_DIR / "stage2_cgan.pt",
            )

    elapsed = time.time() - t0
    (OUTPUT_DIR / "stage2_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Stage 2 cGAN] Finished in {elapsed:.1f}s | Best Val F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 2 Conditional GAN Tree Localizer")
    parser.add_argument("--data-dir", type=str, default=str(CANOPY_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())
