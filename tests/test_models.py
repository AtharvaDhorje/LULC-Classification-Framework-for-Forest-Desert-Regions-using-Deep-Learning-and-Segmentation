"""Unit tests for Stage 1 U-Net (3ch & 48ch), Stage 2 cGAN, clustering, procedural generator, and metrics."""

import numpy as np
import torch

from src.config import URBAN_CONFIGS
from src.data.synthetic_generator import ProceduralUrbanTreeGenerator, render_gaussian_map
from src.metrics import compute_dataset_metrics, match_tree_points
from src.models.cgan import CGANLoss, PatchGANDiscriminator, TreeLocalizationGenerator
from src.models.clustering import UrbanConfigurationClusterer
from src.models.postprocess import extract_tree_peaks
from src.models.unet import SpatioTemporalUNet, bce_dice_loss


def test_unet_rgb_and_48ch_spatiotemporal():
    # 3-channel RGB aerial mode
    m_rgb = SpatioTemporalUNet(in_channels=3, out_channels=1, base_channels=16)
    x_rgb = torch.randn(2, 3, 256, 256)
    y_rgb = m_rgb(x_rgb)
    assert y_rgb.shape == (2, 1, 256, 256)
    loss = bce_dice_loss(y_rgb, torch.zeros_like(y_rgb))
    assert torch.isfinite(loss)

    # 48-channel spatiotemporal mode (12 months x 4 bands -> tree/grass/background)
    m_48 = SpatioTemporalUNet(in_channels=48, out_channels=3, base_channels=16)
    x_48 = torch.randn(1, 48, 256, 256)
    y_48 = m_48(x_48)
    assert y_48.shape == (1, 3, 256, 256)


def test_cgan_forward_and_paper_loss():
    gen = TreeLocalizationGenerator(in_channels=4, out_channels=1, base_channels=16)
    disc = PatchGANDiscriminator(in_channels=5, base_channels=16)
    crit = CGANLoss(lambda_l1=100.0)

    x = torch.randn(2, 4, 256, 256)
    real_y = torch.tanh(torch.randn(2, 1, 256, 256))
    fake_y = gen(x)
    assert fake_y.shape == (2, 1, 256, 256)
    assert fake_y.min() >= -1.0 and fake_y.max() <= 1.0

    prob = gen.predict_prob(x)
    assert prob.min() >= 0.0 and prob.max() <= 1.0

    real_logits = disc(x, real_y)
    fake_logits = disc(x, fake_y.detach())
    d_loss = crit.discriminator_loss(real_logits, fake_logits)
    g_loss, gan_l, l1_l = crit.generator_loss(disc(x, fake_y), fake_y, real_y)
    assert torch.isfinite(d_loss) and torch.isfinite(g_loss) and gan_l >= 0 and l1_l >= 0


def test_procedural_generator_and_peak_recovery():
    gen = ProceduralUrbanTreeGenerator(tile_size=256, seed=123)
    for cfg_name in URBAN_CONFIGS:
        sample = gen.generate_sample(cfg_name)
        assert sample["canopy_mask"].shape == (256, 256)
        assert sample["gaussian_map"].shape == (256, 256)
        assert len(sample["points"]) > 0

        recovered = extract_tree_peaks(sample["gaussian_map"], threshold=0.4, min_distance=6)
        pred_pts = [(p["x"], p["y"]) for p in recovered]
        res = match_tree_points(pred_pts, sample["points"], match_radius_px=4.0)
        assert res["matches"] == len(sample["points"])


def test_clustering_and_metrics():
    pts = [(40.0, 40.0), (120.0, 120.0), (200.0, 180.0)]
    gmap = render_gaussian_map(pts, 256, 256, sigma=3.5)
    mask = (gmap > 0.1).astype(np.float32)

    clusterer = UrbanConfigurationClusterer()
    labeled, classes = clusterer.classify_mask(mask)
    for x, y in pts:
        cat = clusterer.label_point(x, y, labeled, classes)
        assert cat in URBAN_CONFIGS

    m = match_tree_points([(41.0, 40.0), (120.0, 121.0), (200.0, 180.0)], pts, match_radius_px=5.0)
    agg = compute_dataset_metrics([m], mpp=0.5)
    assert agg["recall"] == 1.0
    assert agg["precision"] == 1.0
    assert agg["commission_rate"] == 0.0
    assert agg["omission_rate"] == 0.0
    assert agg["mean_displacement_px"] < 1.0
