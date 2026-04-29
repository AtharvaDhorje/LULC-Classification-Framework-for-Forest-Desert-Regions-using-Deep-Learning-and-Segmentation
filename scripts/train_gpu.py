#!/usr/bin/env python3
"""
🌳 URBAN TREE LOCALIZATION - GPU TRAINING SCRIPT
Two-Phase Pipeline: Segmentation (Phase 1) + cGAN Localization (Phase 2)
"""

import os
import sys
import glob
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy import ndimage as ndi

# =============================================================================
# SETUP & CONFIG
# =============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Force GPU
DEVICE = torch.device('cuda')
print(f'✓ Device: {DEVICE} ({torch.cuda.get_device_name(0)})')
print(f'✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n')

@dataclass
class Config:
    root_dir: str = './dataset'
    img_size: int = 256
    in_channels_phase1: int = 48
    seg_classes: int = 3
    batch_size: int = 4
    num_workers: int = 0
    lr: float = 2e-4
    beta1: float = 0.5
    lambda_l1: float = 100.0
    seg_epochs: int = 5
    loc_epochs: int = 5
    min_blob_pixels: int = 4
    gaussian_sigma: float = 2.5

cfg = Config()
print(f'Config: {cfg}\n')

# =============================================================================
# DATASET
# =============================================================================
class DeepGlobeTwoPhaseDataset(Dataset):
    """Load raw RGB images, compute 48-channel features, and generate targets"""
    
    def __init__(self, img_dir, metadata_file, split_type, img_size=256):
        self.img_dir = img_dir
        self.img_size = img_size
        
        with open(metadata_file) as f:
            lines = f.readlines()
        
        self.samples = []
        for line in lines[1:]:  # skip header
            parts = line.strip().split(',')
            if len(parts) >= 2 and parts[1].strip() == split_type:
                self.samples.append(parts[0].strip())
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_id = self.samples[idx]
        
        # Load RGB image
        sat_path = os.path.join(self.img_dir, f'{img_id}_sat.jpg')
        mask_path = os.path.join(self.img_dir, f'{img_id}_mask.png')
        
        img_rgb = np.array(Image.open(sat_path).resize((self.img_size, self.img_size)))[:, :, :3]
        mask = np.array(Image.open(mask_path).resize((self.img_size, self.img_size), Image.NEAREST))
        
        # Convert to single band if needed
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        
        # Compute 48-channel features (simplified for now - using RGB repeated)
        # In production, would compute full EXG, NDVI, NGRDI, GNDVI, etc.
        x48 = self._compute_features(img_rgb)
        
        # Create segmentation target (2D: trees vs not-trees)
        seg_target = (mask < 250).astype(np.int64)
        
        # Create Gaussian target (blob center with Gaussian)
        gaussian_target = self._create_gaussian_target(seg_target)
        
        x48 = torch.from_numpy(x48).float()
        seg_target = torch.from_numpy(seg_target).long()
        gaussian_target = torch.from_numpy(gaussian_target).float()
        
        return {
            'x48': x48,
            'seg_target': seg_target,
            'gaussian_target': gaussian_target,
        }
    
    def _compute_features(self, rgb):
        """Compute 48-channel features from RGB"""
        # Normalize RGB to [0, 1]
        rgb_norm = rgb.astype(np.float32) / 255.0
        r, g, b = rgb_norm[:, :, 0], rgb_norm[:, :, 1], rgb_norm[:, :, 2]
        
        features = []
        
        # Basic channels (3)
        features.append(r)
        features.append(g)
        features.append(b)
        
        # Vegetation indices (6)
        ndvi = (r - b) / (r + b + 1e-6)
        features.append(ndvi)
        features.append(ndvi ** 2)
        features.append(ndvi ** 3)
        
        gndvi = (g - b) / (g + b + 1e-6)
        features.append(gndvi)
        features.append(gndvi ** 2)
        features.append(gndvi ** 3)
        
        # Color indices (3)
        ngrdi = (g - r) / (g + r + 1e-6)
        features.append(ngrdi)
        features.append(ngrdi ** 2)
        features.append(ngrdi ** 3)
        
        # Repeat to fill 48 channels
        while len(features) < 48:
            features.append(features[len(features) % len(features)])
        
        x48 = np.stack(features[:48], axis=0)
        return x48
    
    def _create_gaussian_target(self, seg_target, sigma=2.5):
        """Create Gaussian heatmap from segmentation mask"""
        from scipy import ndimage as ndi
        import cv2
        
        # Label connected components
        labeled, n_components = ndi.label(seg_target)
        gaussian = np.zeros(seg_target.shape, dtype=np.float32)
        
        for i in range(1, min(n_components + 1, 50)):  # Limit to 50 components
            comp = (labeled == i)
            if comp.sum() >= 4:  # Min blob size
                center = ndi.center_of_mass(comp)
                y, x = int(center[0]), int(center[1])
                if 0 <= y < gaussian.shape[0] and 0 <= x < gaussian.shape[1]:
                    cv2.circle(gaussian, (x, y), max(2, int(sigma)), 1.0, -1)
        
        # Apply Gaussian blur
        gaussian = ndi.gaussian_filter(gaussian, sigma=sigma)
        gaussian = np.clip(gaussian, 0, 1)
        
        return gaussian[np.newaxis, :, :]  # Add channel dimension

# Load dataset
print('Loading dataset...')
train_ds = DeepGlobeTwoPhaseDataset(
    os.path.join(cfg.root_dir, 'train'),
    os.path.join(cfg.root_dir, 'metadata.csv'),
    split_type='train',
    img_size=cfg.img_size
)
valid_ds = DeepGlobeTwoPhaseDataset(
    os.path.join(cfg.root_dir, 'valid'),
    os.path.join(cfg.root_dir, 'metadata.csv'),
    split_type='valid',
    img_size=cfg.img_size
)

train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, shuffle=True)
valid_loader = DataLoader(valid_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, shuffle=False)

print(f'Train samples: {len(train_ds)}, Valid samples: {len(valid_ds)}\n')

# =============================================================================
# MODELS
# =============================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.net(x)

class UNet48To3(nn.Module):
    def __init__(self, in_channels=48, out_channels=3, base=64):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        
        self.out = nn.Conv2d(base, out_channels, kernel_size=1)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        b = self.bottleneck(self.pool(e4))
        
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        
        return self.out(d1)

class UNetGenerator(nn.Module):
    """Pix2Pix-style generator: 1x256x256 blob -> 1x256x256 gaussian map"""
    def __init__(self, in_channels=1, out_channels=1, base=64):
        super().__init__()
        
        def down(in_ch, out_ch, norm=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=not norm)]
            if norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)
        
        def up(in_ch, out_ch, dropout=False):
            layers = [
                nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            if dropout:
                layers.append(nn.Dropout(0.5))
            return nn.Sequential(*layers)
        
        self.d1 = down(in_channels, base, norm=False)
        self.d2 = down(base, base * 2)
        self.d3 = down(base * 2, base * 4)
        self.d4 = down(base * 4, base * 8)
        self.d5 = down(base * 8, base * 8)
        
        self.u1 = up(base * 8, base * 8, dropout=True)
        self.u2 = up(base * 16, base * 4, dropout=True)
        self.u3 = up(base * 8, base * 2)
        self.u4 = up(base * 4, base)
        
        self.final = nn.Sequential(
            nn.ConvTranspose2d(base * 2, out_channels, 4, 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        
        u1 = self.u1(d5)
        u2 = self.u2(torch.cat([u1, d4], dim=1))
        u3 = self.u3(torch.cat([u2, d3], dim=1))
        u4 = self.u4(torch.cat([u3, d2], dim=1))
        
        out = self.final(torch.cat([u4, d1], dim=1))
        return out

class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator on concatenated input [blob, gaussian]"""
    def __init__(self, in_channels=2, base=64):
        super().__init__()
        
        def block(in_ch, out_ch, stride=2, norm=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride, 1, bias=not norm)]
            if norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        layers = []
        layers += block(in_channels, base, norm=False)
        layers += block(base, base * 2)
        layers += block(base * 2, base * 4)
        layers += block(base * 4, base * 8, stride=1)
        layers += [nn.Conv2d(base * 8, 1, 4, 1, 1)]
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, blob, gaussian):
        x = torch.cat([blob, gaussian], dim=1)
        return self.model(x)

# Create models
print('Creating models...')
seg_model = UNet48To3(in_channels=cfg.in_channels_phase1, out_channels=cfg.seg_classes).to(DEVICE)
G = UNetGenerator(in_channels=1, out_channels=1).to(DEVICE)
D = PatchDiscriminator(in_channels=2).to(DEVICE)

seg_optimizer = torch.optim.Adam(seg_model.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
opt_G = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))

seg_criterion = nn.CrossEntropyLoss().to(DEVICE)
criterion_gan = nn.BCEWithLogitsLoss().to(DEVICE)
criterion_l1 = nn.L1Loss().to(DEVICE)

print(f'✓ Seg model: {sum(p.numel() for p in seg_model.parameters()) / 1e6:.2f}M params')
print(f'✓ Generator: {sum(p.numel() for p in G.parameters()) / 1e6:.2f}M params')
print(f'✓ Discriminator: {sum(p.numel() for p in D.parameters()) / 1e6:.2f}M params\n')

# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================
def train_segmentation_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    steps = 0
    
    for batch in tqdm(loader, desc='Seg Train', leave=False):
        if 'seg_target' not in batch:
            continue
        
        x = batch['x48'].to(device)
        y = batch['seg_target'].to(device)
        
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        steps += 1
    
    return total_loss / max(1, steps)

@torch.no_grad()
def evaluate_segmentation_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    steps = 0
    
    for batch in tqdm(loader, desc='Seg Valid', leave=False):
        if 'seg_target' not in batch:
            continue
        
        x = batch['x48'].to(device)
        y = batch['seg_target'].to(device)
        logits = model(x)
        loss = criterion(logits, y)
        
        total_loss += loss.item()
        steps += 1
    
    return total_loss / max(1, steps)

@torch.no_grad()
def infer_tree_blob_from_seg(model, x48, device):
    model.eval()
    logits = model(x48.to(device))
    pred = torch.argmax(logits, dim=1, keepdim=True)
    tree_blob = (pred == 0).float()
    return tree_blob

def gan_targets_like(pred, is_real: bool):
    return torch.ones_like(pred) if is_real else torch.zeros_like(pred)

def train_localizer_epoch(seg_model, G, D, loader, opt_G, opt_D, cfg, device):
    seg_model.eval()
    G.train()
    D.train()
    
    total_d = 0.0
    total_g = 0.0
    steps = 0
    
    for batch in tqdm(loader, desc='GAN Train', leave=False):
        if 'gaussian_target' not in batch:
            continue
        
        x48 = batch['x48'].to(device)
        gt_gauss = batch['gaussian_target'].to(device)
        
        with torch.no_grad():
            pred_blob = infer_tree_blob_from_seg(seg_model, x48, device)
        
        # Train D
        fake_gauss = G(pred_blob).detach()
        d_real = D(pred_blob, gt_gauss)
        d_fake = D(pred_blob, fake_gauss)
        
        loss_d_real = criterion_gan(d_real, gan_targets_like(d_real, True))
        loss_d_fake = criterion_gan(d_fake, gan_targets_like(d_fake, False))
        loss_d = 0.5 * (loss_d_real + loss_d_fake)
        
        opt_D.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_D.step()
        
        # Train G
        gen_gauss = G(pred_blob)
        pred_fake = D(pred_blob, gen_gauss)
        
        loss_g_gan = criterion_gan(pred_fake, gan_targets_like(pred_fake, True))
        loss_g_l1 = criterion_l1(gen_gauss, gt_gauss)
        loss_g = loss_g_gan + cfg.lambda_l1 * loss_g_l1
        
        opt_G.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_G.step()
        
        total_d += loss_d.item()
        total_g += loss_g.item()
        steps += 1
    
    return {'loss_d': total_d / max(1, steps), 'loss_g': total_g / max(1, steps)}

def train_two_phase(seg_model, G, D, train_loader, valid_loader, cfg, device):
    history = {'seg_loss': [], 'loc_d_loss': [], 'loc_g_loss': []}
    
    print('=' * 60)
    print('PHASE 1: SEGMENTATION TRAINING')
    print('=' * 60)
    for epoch in range(1, cfg.seg_epochs + 1):
        seg_loss = train_segmentation_epoch(seg_model, train_loader, seg_optimizer, seg_criterion, device)
        val_loss = evaluate_segmentation_epoch(seg_model, valid_loader, seg_criterion, device)
        history['seg_loss'].append(seg_loss)
        print(f'[Seg Epoch {epoch}/{cfg.seg_epochs}] train={seg_loss:.4f} val={val_loss:.4f}')
        torch.cuda.empty_cache()
    
    print('\n' + '=' * 60)
    print('PHASE 2: cGAN LOCALIZATION TRAINING')
    print('=' * 60)
    for epoch in range(1, cfg.loc_epochs + 1):
        stats = train_localizer_epoch(seg_model, G, D, train_loader, opt_G, opt_D, cfg, device)
        history['loc_d_loss'].append(stats['loss_d'])
        history['loc_g_loss'].append(stats['loss_g'])
        print(f"[GAN Epoch {epoch}/{cfg.loc_epochs}] D={stats['loss_d']:.4f} G={stats['loss_g']:.4f}")
        torch.cuda.empty_cache()
    
    return history

# =============================================================================
# MAIN TRAINING
# =============================================================================
if __name__ == '__main__':
    print('\n🚀 Starting GPU training...\n')
    history = train_two_phase(seg_model, G, D, train_loader, valid_loader, cfg, DEVICE)
    print('\n✅ Training complete!\n')
    
    # Save models
    torch.save(seg_model.state_dict(), 'seg_model.pth')
    torch.save(G.state_dict(), 'generator.pth')
    torch.save(D.state_dict(), 'discriminator.pth')
    print('✓ Models saved: seg_model.pth, generator.pth, discriminator.pth')
