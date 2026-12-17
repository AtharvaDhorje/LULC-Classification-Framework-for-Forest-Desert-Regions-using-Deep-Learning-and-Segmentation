"""Stage 2: Conditional GAN (Pix2Pix-style cGAN) for Individual Tree Localization.

Implements Phase 2 from Figure 3 & Page 6 of Firoze et al. (CACM 2026):
  - Generator G: U-Net encoder-decoder with Dropout in the decoding path and Tanh output
    producing continuous Gaussian disc probability maps G(X).
  - Discriminator D: PatchGAN discriminator evaluating Concat(X, Y) vs Concat(X, G(X)).
  - Objective: L_total = L_GAN + lambda * L_L1, with lambda = 100, Adam(lr=2e-4, beta1=0.5).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, normalize: bool = True) -> None:
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not normalize)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return torch.cat([x, skip], dim=1)


class TreeLocalizationGenerator(nn.Module):
    """Pix2Pix U-Net Generator translating canopy/RGB input X -> Gaussian disc map G(X).

    Output is in [-1, 1] via Tanh (matching Figure 3 of the paper); helper
    `predict_prob()` rescales to [0, 1] for peak detection.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        base_channels: int = 64,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        c = base_channels

        # 256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4
        self.d1 = DownBlock(in_channels, c, normalize=False)
        self.d2 = DownBlock(c, c * 2)
        self.d3 = DownBlock(c * 2, c * 4)
        self.d4 = DownBlock(c * 4, c * 8)
        self.d5 = DownBlock(c * 8, c * 8)
        self.d6 = DownBlock(c * 8, c * 8)

        # Decoding path with dropout (Page 6: "dropout is applied in the decoding path")
        self.u1 = UpBlock(c * 8, c * 8, dropout=dropout)
        self.u2 = UpBlock(c * 16, c * 8, dropout=dropout)
        self.u3 = UpBlock(c * 16, c * 4, dropout=dropout * 0.5)
        self.u4 = UpBlock(c * 8, c * 2, dropout=0.0)
        self.u5 = UpBlock(c * 4, c, dropout=0.0)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(c * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.d1(x)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        s4 = self.d4(s3)
        s5 = self.d5(s4)
        b = self.d6(s5)

        u1 = self.u1(b, s5)
        u2 = self.u2(u1, s4)
        u3 = self.u3(u2, s3)
        u4 = self.u4(u3, s2)
        u5 = self.u5(u4, s1)
        return self.final(u5)

    def predict_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Return Gaussian disc probability map rescaled to [0, 1]."""
        return (self.forward(x) + 1.0) * 0.5


class PatchGANDiscriminator(nn.Module):
    """PatchGAN Discriminator D(X, Y) distinguishing real vs generated Gaussian disc maps."""

    def __init__(self, in_channels: int = 5, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, c, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 4, c * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, y], dim=1))


def init_weights_normal(module: nn.Module) -> None:
    """Standard Pix2Pix Gaussian weight initialization (mean=0, std=0.02)."""
    classname = module.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


class CGANLoss(nn.Module):
    """Paper Page 6 objective: L_total = L_GAN + lambda * L_L1 (lambda = 100).

    Applies mild positive-peak upweighting on L1 so sparse Gaussian tree centers
    are sharply reconstructed instead of smoothed toward background.
    """

    def __init__(self, lambda_l1: float = 100.0, peak_weight: float = 4.0) -> None:
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.peak_weight = peak_weight
        self.bce = nn.BCEWithLogitsLoss()

    def discriminator_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        loss_real = self.bce(real_logits, torch.ones_like(real_logits))
        loss_fake = self.bce(fake_logits, torch.zeros_like(fake_logits))
        return 0.5 * (loss_real + loss_fake)

    def generator_loss(
        self,
        fake_logits: torch.Tensor,
        fake_y: torch.Tensor,
        real_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_gan = self.bce(fake_logits, torch.ones_like(fake_logits))
        # real_y is in [-1, 1]; pixels > -0.8 belong to Gaussian tree discs
        weights = torch.where(real_y > -0.8, self.peak_weight, 1.0)
        loss_l1 = (weights * torch.abs(real_y - fake_y)).mean()
        total = loss_gan + self.lambda_l1 * loss_l1
        return total, loss_gan, loss_l1
