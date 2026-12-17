"""Configuration and paper constants for Urban Tree Localization (DOI: 10.1145/3762636).

All default hyperparameters and procedural rules match:
Firoze et al., "Where Are the City Trees? Monitoring Urban Trees across the U.S.
Using Generative AI", Communications of the ACM, Vol. 69, No. 4, April 2026.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CANOPY_DATA_DIR = DATA_DIR / "tree_canopies"
URBANTREE3D_DIR = DATA_DIR / "urbantree3d"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"

# Urban configuration types (Section: Segmentation & Clustering, Figure 5)
URBAN_CONFIGS: Tuple[str, ...] = ("residential", "roadside", "park", "others")
CONFIG_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(URBAN_CONFIGS)}
ID_TO_CONFIG: Dict[int, str] = {idx: name for idx, name in enumerate(URBAN_CONFIGS)}

# Color coding matching Figure 5 of the paper (RGB tuples)
# green = park, yellow = roadside, blue = residential, teal = others
CONFIG_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "park": (46, 204, 113),        # green
    "roadside": (241, 196, 15),    # yellow
    "residential": (52, 152, 219), # blue
    "others": (26, 188, 156),      # teal
}


@dataclass(frozen=True)
class UniversalRules:
    """Table 1: Universal rules (U) extracted from ANSI A300 standards."""

    no_overlap: bool = True
    min_tree_to_tree_m: float = 4.0       # U2: half of Field of Neighborhood (FON) = 4m
    min_tree_to_building_m: float = 3.7   # U3: ANSI A300 heuristically extracted = 3.7m
    min_tree_to_street_m: float = 2.5     # U4: ANSI A300 heuristically extracted = 2.5m


@dataclass(frozen=True)
class ClusterRule:
    """Table 1: Cluster-specific procedural rules (V) per urban configuration."""

    name: str
    d_bldg_m: float    # Average distance from buildings (m)
    d_street_m: float  # Average distance from streets/roads (m)
    w_corner: float    # Ratio of trees along the corner/boundary of a vegetation segment
    w_inside: float    # Ratio of trees in the inner area of a vegetation segment


# Exact optimized parameters from Table 1 of the paper
CLUSTER_RULES: Dict[str, ClusterRule] = {
    "residential": ClusterRule("residential", d_bldg_m=2.0, d_street_m=1.0, w_corner=0.5, w_inside=0.5),
    "roadside": ClusterRule("roadside", d_bldg_m=2.0, d_street_m=1.0, w_corner=0.9, w_inside=0.1),
    "others": ClusterRule("others", d_bldg_m=3.0, d_street_m=1.0, w_corner=0.6, w_inside=0.4),
    "park": ClusterRule("park", d_bldg_m=4.0, d_street_m=1.0, w_corner=0.7, w_inside=0.3),
}


@dataclass
class PipelineConfig:
    """Hyperparameters for Stage 1 (U-Net), Stage 2 (cGAN), and inference."""

    tile_size: int = 256                  # Optimal tile size (Page 6): 256 x 256 px
    default_mpp: float = 0.3125           # ~80m / 256px (or 3.0 mpp for PlanetScope)
    gaussian_sigma: float = 3.5           # Gaussian disc sigma in pixels on 256x256 map
    lambda_l1: float = 100.0              # Paper Page 6: L_total = L_GAN + 100 * L_L1
    lr: float = 2e-4                      # Paper Page 6: Adam lr = 2e-4
    beta1: float = 0.5                    # Paper Page 6: Adam beta1 = 0.5
    beta2: float = 0.999
    peak_threshold: float = 0.60          # Peak detection threshold on Gaussian probability map
    peak_min_distance: int = 7            # Minimum pixel separation between detected tree peaks
    match_radius_px: float = 12.0         # Bipartite matching tolerance for evaluation
    seed: int = 42
    universal_rules: UniversalRules = field(default_factory=UniversalRules)
