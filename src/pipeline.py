"""End-to-end Urban Tree Localization & Monitoring Pipeline.

Connects:
  1. Stage 1: SpatioTemporalUNet -> tree canopy segmentation mask
  2. Urban Configuration Clustering -> park / roadside / residential / others
  3. Stage 2: TreeLocalizationGenerator (cGAN) -> Gaussian disc probability map
  4. Post-processing -> discrete tree coordinates (x, y, confidence, category)
  5. Visualization -> color-coded overlay image (Figure 5 palette) + before/after diff (Figure 7)
"""

import io
import base64
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw
import torch

from src.config import (
    CHECKPOINT_DIR,
    CONFIG_COLORS_RGB,
    PipelineConfig,
    URBAN_CONFIGS,
)
from src.models.cgan import TreeLocalizationGenerator
from src.models.clustering import UrbanConfigurationClusterer
from src.models.postprocess import extract_tree_peaks
from src.models.unet import SpatioTemporalUNet


class UrbanTreePipeline:
    """Two-stage generative AI pipeline for individual urban tree localization."""

    def __init__(
        self,
        stage1_ckpt: Optional[Path] = None,
        stage2_ckpt: Optional[Path] = None,
        config: Optional[PipelineConfig] = None,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = config or PipelineConfig()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.stage1_ckpt = Path(stage1_ckpt) if stage1_ckpt else CHECKPOINT_DIR / "stage1_unet.pt"
        self.stage2_ckpt = Path(stage2_ckpt) if stage2_ckpt else CHECKPOINT_DIR / "stage2_cgan.pt"

        self.segmenter = SpatioTemporalUNet(in_channels=3, out_channels=1, base_channels=32).to(self.device)
        self.generator = TreeLocalizationGenerator(in_channels=4, out_channels=1, base_channels=64).to(self.device)
        self.clusterer = UrbanConfigurationClusterer(n_clusters=4, seed=self.cfg.seed)

        self.stage1_loaded = False
        self.stage2_loaded = False
        self._load_checkpoints()

        self.segmenter.eval()
        self.generator.eval()

    def _load_checkpoints(self) -> None:
        if self.stage1_ckpt.exists():
            state = torch.load(self.stage1_ckpt, map_location=self.device, weights_only=True)
            sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
            self.segmenter.load_state_dict(sd)
            self.stage1_loaded = True

        if self.stage2_ckpt.exists():
            state = torch.load(self.stage2_ckpt, map_location=self.device, weights_only=True)
            sd = state["generator_state_dict"] if isinstance(state, dict) and "generator_state_dict" in state else state
            self.generator.load_state_dict(sd)
            self.stage2_loaded = True

    def _preprocess_pil(self, image: Image.Image) -> Tuple[np.ndarray, Tuple[int, int]]:
        orig_size = image.size  # (W, H)
        rgb = image.convert("RGB").resize((self.cfg.tile_size, self.cfg.tile_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return arr, orig_size

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        threshold: Optional[float] = None,
        min_distance: Optional[int] = None,
        mpp: Optional[float] = None,
    ) -> Dict[str, object]:
        """Run full 2-stage inference on a single aerial/satellite tile."""
        thresh = self.cfg.peak_threshold if threshold is None else threshold
        min_dist = self.cfg.peak_min_distance if min_distance is None else min_distance
        meters_per_px = self.cfg.default_mpp if mpp is None else mpp

        rgb_arr, (orig_w, orig_h) = self._preprocess_pil(image)
        rgb_t = torch.from_numpy(rgb_arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        # Stage 1: Segmentation U-Net
        seg_logits = self.segmenter(rgb_t)
        canopy_prob = torch.sigmoid(seg_logits)
        canopy_np = canopy_prob[0, 0].cpu().numpy()

        # Urban Configuration Clustering
        labeled_blobs, blob_classes = self.clusterer.classify_mask(canopy_np)

        # Stage 2: Conditional GAN Localization (RGB + Binarized Canopy Mask -> Gaussian Discs)
        # Binarize Stage 1 canopy probability so Stage 2 receives the same crisp blob domain
        # it was trained on (Phase 1 -> Phase 2 contract in Figure 3).
        canopy_bin = (canopy_prob >= 0.5).float()
        cgan_in = torch.cat([rgb_t * 2.0 - 1.0, canopy_bin * 2.0 - 1.0], dim=1)
        gaussian_prob = self.generator.predict_prob(cgan_in)[0, 0].cpu().numpy()

        # Peak detection
        peaks = extract_tree_peaks(
            gaussian_prob,
            threshold=thresh,
            min_distance=min_dist,
            canopy_mask=canopy_np if self.stage1_loaded else None,
        )

        # Tag each tree with urban configuration and scale back to original tile dimensions
        scale_x = orig_w / float(self.cfg.tile_size)
        scale_y = orig_h / float(self.cfg.tile_size)
        trees: List[Dict[str, object]] = []
        category_counts: Counter = Counter({k: 0 for k in URBAN_CONFIGS})

        for idx, pt in enumerate(peaks):
            cat = self.clusterer.label_point(pt["x"], pt["y"], labeled_blobs, blob_classes)
            category_counts[cat] += 1
            trees.append(
                {
                    "id": idx,
                    "x_tile": pt["x"],
                    "y_tile": pt["y"],
                    "x": round(pt["x"] * scale_x, 2),
                    "y": round(pt["y"] * scale_y, 2),
                    "confidence": pt["confidence"],
                    "category": cat,
                }
            )

        canopy_cover_pct = round(float((canopy_np >= 0.5).mean() * 100.0), 2)
        tile_area_m2 = (self.cfg.tile_size * meters_per_px) ** 2
        tile_area_acres = tile_area_m2 / 4046.8564
        trees_per_acre = round(len(trees) / max(tile_area_acres, 1e-6), 2)

        return {
            "tile_size": self.cfg.tile_size,
            "original_size": {"width": orig_w, "height": orig_h},
            "mpp": meters_per_px,
            "tree_count": len(trees),
            "canopy_cover_pct": canopy_cover_pct,
            "trees_per_acre": trees_per_acre,
            "category_counts": dict(category_counts),
            "trees": trees,
            "canopy_mask": canopy_np,
            "gaussian_map": gaussian_prob,
            "rgb_tile": rgb_arr,
        }

    def render_overlay(self, result: Dict[str, object], show_canopy: bool = True) -> Image.Image:
        """Render color-coded tree localization overlay matching Figure 5 of the paper."""
        rgb = (np.clip(result["rgb_tile"], 0.0, 1.0) * 255.0).astype(np.uint8)
        canopy = result["canopy_mask"]

        if show_canopy:
            # Subtle green tint over segmented canopy regions
            tint = np.zeros_like(rgb, dtype=np.float32)
            tint[:, :, 1] = 190.0
            alpha = np.clip((canopy >= 0.5).astype(np.float32) * 0.28, 0.0, 0.28)[:, :, None]
            blended = rgb.astype(np.float32) * (1.0 - alpha) + tint * alpha
            canvas = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        else:
            canvas = Image.fromarray(rgb, mode="RGB")

        draw = ImageDraw.Draw(canvas)
        for tree in result["trees"]:
            x = float(tree["x_tile"])
            y = float(tree["y_tile"])
            cat = str(tree["category"])
            color = CONFIG_COLORS_RGB.get(cat, (26, 188, 156))
            r = 4
            # Outer white ring + colored inner dot for high contrast
            draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill=(255, 255, 255))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

        return canvas

    def render_diagnostic_panel(self, result: Dict[str, object]) -> Image.Image:
        """Create a 4-panel horizontal diagnostic strip: RGB | Canopy Mask | Gaussian Map | Overlay."""
        ts = self.cfg.tile_size
        rgb_img = Image.fromarray((np.clip(result["rgb_tile"], 0.0, 1.0) * 255).astype(np.uint8))

        canopy_u8 = (np.clip(result["canopy_mask"], 0.0, 1.0) * 255).astype(np.uint8)
        canopy_rgb = np.stack([canopy_u8 // 4, canopy_u8, canopy_u8 // 3], axis=-1)
        canopy_img = Image.fromarray(canopy_rgb)

        gauss_u8 = (np.clip(result["gaussian_map"], 0.0, 1.0) * 255).astype(np.uint8)
        gauss_rgb = np.stack([gauss_u8, np.clip(gauss_u8 * 0.7, 0, 255).astype(np.uint8), (255 - gauss_u8) // 4], axis=-1)
        gauss_img = Image.fromarray(gauss_rgb)

        overlay_img = self.render_overlay(result)

        panel = Image.new("RGB", (ts * 4, ts))
        panel.paste(rgb_img, (0, 0))
        panel.paste(canopy_img, (ts, 0))
        panel.paste(gauss_img, (ts * 2, 0))
        panel.paste(overlay_img, (ts * 3, 0))
        return panel

    def compare_before_after(
        self,
        before_image: Image.Image,
        after_image: Image.Image,
        threshold: Optional[float] = None,
        min_distance: Optional[int] = None,
        mpp: Optional[float] = None,
    ) -> Dict[str, object]:
        """Before/after temporal change detection (inspired by Figure 7: Camp Fire / MillionTreesNYC)."""
        before = self.predict(before_image, threshold=threshold, min_distance=min_distance, mpp=mpp)
        after = self.predict(after_image, threshold=threshold, min_distance=min_distance, mpp=mpp)

        delta_trees = after["tree_count"] - before["tree_count"]
        pct_change = round((delta_trees / max(before["tree_count"], 1)) * 100.0, 2)
        delta_canopy = round(after["canopy_cover_pct"] - before["canopy_cover_pct"], 2)

        before_overlay = self.render_overlay(before)
        after_overlay = self.render_overlay(after)
        side_by_side = Image.new("RGB", (self.cfg.tile_size * 2, self.cfg.tile_size))
        side_by_side.paste(before_overlay, (0, 0))
        side_by_side.paste(after_overlay, (self.cfg.tile_size, 0))

        return {
            "before_tree_count": before["tree_count"],
            "after_tree_count": after["tree_count"],
            "net_tree_change": delta_trees,
            "pct_tree_change": pct_change,
            "before_canopy_cover_pct": before["canopy_cover_pct"],
            "after_canopy_cover_pct": after["canopy_cover_pct"],
            "delta_canopy_cover_pct": delta_canopy,
            "before_categories": before["category_counts"],
            "after_categories": after["category_counts"],
            "comparison_overlay": side_by_side,
        }


def pil_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL Image as a base64 PNG string."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
