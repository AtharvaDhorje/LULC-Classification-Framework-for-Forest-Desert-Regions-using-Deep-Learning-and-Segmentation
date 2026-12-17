"""Procedural Synthetic Data Generator implementing Table 1 & Figure 3 of Firoze et al. (2026).

Generates paired (Tree Canopy Blob Mask X, Gaussian Disc Probability Map Y) tiles
conditioned on urban configuration rules (residential, roadside, park, others) and
universal ANSI A300 spatial constraints (U1-U4).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.config import CLUSTER_RULES, CONFIG_TO_ID, URBAN_CONFIGS, UniversalRules


def render_gaussian_map(
    points: List[Tuple[float, float]],
    height: int = 256,
    width: int = 256,
    sigma: float = 3.5,
) -> np.ndarray:
    """Render a continuous [0, 1] probability map of Gaussian discs at tree centers."""
    heatmap = np.zeros((height, width), dtype=np.float32)
    if not points:
        return heatmap

    radius = int(np.ceil(3.0 * sigma))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2)).astype(np.float32)

    for cx, cy in points:
        ix, iy = int(round(cx)), int(round(cy))
        x0, x1 = max(0, ix - radius), min(width, ix + radius + 1)
        y0, y1 = max(0, iy - radius), min(height, iy + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        kx0 = x0 - (ix - radius)
        ky0 = y0 - (iy - radius)
        kx1 = kx0 + (x1 - x0)
        ky1 = ky0 + (y1 - y0)
        heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], kernel[ky0:ky1, kx0:kx1])

    return heatmap


def render_canopy_blob_mask(
    points: List[Tuple[float, float]],
    radii: List[float],
    height: int = 256,
    width: int = 256,
) -> np.ndarray:
    """Render binary canopy blob mask (union of overlapping tree crowns)."""
    mask = np.zeros((height, width), dtype=np.float32)
    yy, xx = np.ogrid[:height, :width]
    for (cx, cy), r in zip(points, radii):
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask[dist2 <= r * r] = 1.0
    return mask


class ProceduralUrbanTreeGenerator:
    """Generates synthetic (canopy_blob, gaussian_disc_map, points, config_id) samples
    following the tiered Universal (U) + Cluster-Specific (V) procedural rules from Table 1.
    """

    def __init__(
        self,
        tile_size: int = 256,
        tile_meters: float = 80.0,
        sigma: float = 3.5,
        universal_rules: Optional[UniversalRules] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.tile_size = tile_size
        self.tile_meters = tile_meters
        self.px_per_m = tile_size / tile_meters
        self.sigma = sigma
        self.u_rules = universal_rules or UniversalRules()
        self.rng = np.random.default_rng(seed)

    def _valid_point(
        self,
        x: float,
        y: float,
        existing: List[Tuple[float, float]],
        min_dist_px: float,
    ) -> bool:
        if x < 6 or x >= self.tile_size - 6 or y < 6 or y >= self.tile_size - 6:
            return False
        min_d2 = min_dist_px * min_dist_px
        for ex, ey in existing:
            if (x - ex) ** 2 + (y - ey) ** 2 < min_d2:
                return False
        return True

    def generate_sample(self, config_name: Optional[str] = None) -> Dict[str, object]:
        """Generate one synthetic tile for the specified urban configuration."""
        if config_name is None:
            config_name = str(self.rng.choice(URBAN_CONFIGS))
        rule = CLUSTER_RULES[config_name]

        # Convert Universal Rule U2 (min tree-to-tree distance = 4m) into pixels
        min_dist_px = max(7.0, self.u_rules.min_tree_to_tree_m * self.px_per_m * 0.75)

        points: List[Tuple[float, float]] = []
        radii: List[float] = []

        if config_name == "roadside":
            # Linear corridors along streets with high w_corner = 0.9
            num_corridors = int(self.rng.integers(1, 3))
            for _ in range(num_corridors):
                horizontal = bool(self.rng.integers(0, 2))
                offset = float(self.rng.uniform(24, self.tile_size - 24))
                spacing = float(self.rng.uniform(min_dist_px * 1.1, min_dist_px * 2.2))
                pos = float(self.rng.uniform(12, 32))
                while pos < self.tile_size - 12:
                    jitter_perp = float(self.rng.normal(0, 2.5))
                    jitter_along = float(self.rng.normal(0, 2.0))
                    x = pos + jitter_along if horizontal else offset + jitter_perp
                    y = offset + jitter_perp if horizontal else pos + jitter_along
                    if self._valid_point(x, y, points, min_dist_px):
                        points.append((x, y))
                        radii.append(float(self.rng.uniform(8.0, 14.0)))
                    pos += spacing

        elif config_name == "park":
            # Dense multi-tree overlapping clusters with interior & boundary trees
            num_groves = int(self.rng.integers(2, 5))
            for _ in range(num_groves):
                gx = float(self.rng.uniform(35, self.tile_size - 35))
                gy = float(self.rng.uniform(35, self.tile_size - 35))
                grove_r = float(self.rng.uniform(28, 65))
                target = int(self.rng.integers(8, 22))
                for _ in range(target * 4):
                    if len(points) >= 85:
                        break
                    # Sample boundary vs interior according to w_corner / w_inside
                    if self.rng.random() < rule.w_corner:
                        r = grove_r * float(self.rng.uniform(0.65, 1.0))
                    else:
                        r = grove_r * float(np.sqrt(self.rng.uniform(0.0, 0.45)))
                    theta = float(self.rng.uniform(0, 2 * np.pi))
                    x, y = gx + r * np.cos(theta), gy + r * np.sin(theta)
                    if self._valid_point(x, y, points, min_dist_px):
                        points.append((x, y))
                        radii.append(float(self.rng.uniform(9.0, 16.0)))

        elif config_name == "residential":
            # Parcel-like scattered patches respecting building setbacks (U3)
            num_lots = int(self.rng.integers(3, 8))
            for _ in range(num_lots):
                lx = float(self.rng.uniform(25, self.tile_size - 25))
                ly = float(self.rng.uniform(25, self.tile_size - 25))
                n_trees = int(self.rng.integers(2, 6))
                for _ in range(n_trees * 4):
                    x = lx + float(self.rng.normal(0, 16.0))
                    y = ly + float(self.rng.normal(0, 16.0))
                    if self._valid_point(x, y, points, min_dist_px):
                        points.append((x, y))
                        radii.append(float(self.rng.uniform(7.5, 13.5)))

        else:  # "others"
            # Mixed irregular clusters (commercial/industrial edges & open lots)
            target = int(self.rng.integers(6, 25))
            for _ in range(target * 5):
                if len(points) >= target:
                    break
                x = float(self.rng.uniform(14, self.tile_size - 14))
                y = float(self.rng.uniform(14, self.tile_size - 14))
                if self._valid_point(x, y, points, min_dist_px):
                    points.append((x, y))
                    radii.append(float(self.rng.uniform(7.0, 15.0)))

        blob_mask = render_canopy_blob_mask(points, radii, self.tile_size, self.tile_size)
        gaussian_map = render_gaussian_map(points, self.tile_size, self.tile_size, sigma=self.sigma)

        return {
            "canopy_mask": blob_mask,
            "gaussian_map": gaussian_map,
            "points": points,
            "radii": radii,
            "config_name": config_name,
            "config_id": CONFIG_TO_ID[config_name],
        }
