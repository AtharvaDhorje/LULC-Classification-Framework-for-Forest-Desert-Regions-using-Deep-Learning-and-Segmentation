"""Urban Configuration Clustering (Phase 1 -> Phase 2 bridge, Page 5 of paper).

Classifies connected tree canopy blobs into the 4 urban configuration types:
  - park:        large, dense, contiguous canopy groves
  - roadside:    elongated, linear corridors along streets (high aspect ratio)
  - residential: small-to-medium compact parcel clusters
  - others:      irregular / mixed / isolated canopy patches
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans

from src.config import URBAN_CONFIGS


def extract_blob_features(mask: np.ndarray, min_area: int = 12) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Label connected canopy blobs and extract morphological features per blob."""
    binary = (mask >= 0.5).astype(np.int32)
    labeled, num_blobs = ndimage.label(binary)
    h, w = binary.shape
    tile_area = float(h * w)
    blobs: List[Dict[str, float]] = []

    slices = ndimage.find_objects(labeled)
    for blob_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub = labeled[slc] == blob_id
        area = int(sub.sum())
        if area < min_area:
            labeled[slc][sub] = 0
            continue

        bh, bw = sub.shape
        bbox_area = float(max(1, bh * bw))
        fill_ratio = float(area) / bbox_area
        aspect_ratio = float(max(bh, bw)) / float(max(1, min(bh, bw)))
        area_frac = float(area) / tile_area

        ys, xs = np.where(sub)
        cy = float(slc[0].start + ys.mean())
        cx = float(slc[1].start + xs.mean())
        border_dist = min(cx, cy, w - 1 - cx, h - 1 - cy) / float(min(h, w))

        # Approximate perimeter via morphological erosion
        eroded = ndimage.binary_erosion(sub)
        perimeter = float(max(1, (sub ^ eroded).sum()))
        compactness = float(4.0 * np.pi * area) / (perimeter * perimeter)

        blobs.append(
            {
                "blob_id": blob_id,
                "area": float(area),
                "area_frac": area_frac,
                "aspect_ratio": aspect_ratio,
                "fill_ratio": fill_ratio,
                "compactness": compactness,
                "border_dist": border_dist,
                "cx": cx,
                "cy": cy,
            }
        )

    return labeled, blobs


def classify_blob_heuristic(feat: Dict[str, float]) -> str:
    """Domain-guided heuristic matching the paper's 4 urban configuration types."""
    if feat["area_frac"] >= 0.075 and feat["fill_ratio"] >= 0.35:
        return "park"
    if feat["aspect_ratio"] >= 2.2 or (feat["aspect_ratio"] >= 1.75 and feat["border_dist"] < 0.18):
        return "roadside"
    if feat["area_frac"] <= 0.035 and feat["fill_ratio"] >= 0.42:
        return "residential"
    return "others"


class UrbanConfigurationClusterer:
    """K-means (k=4) clusterer with heuristic fallback for single-tile inference."""

    def __init__(self, n_clusters: int = 4, seed: int = 42) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.kmeans: Optional[KMeans] = None
        self.cluster_to_name: Dict[int, str] = {}

    @staticmethod
    def _feature_vector(feat: Dict[str, float]) -> List[float]:
        return [
            np.log1p(feat["area"]),
            feat["aspect_ratio"],
            feat["fill_ratio"],
            feat["compactness"],
            feat["border_dist"],
        ]

    def fit(self, masks: List[np.ndarray]) -> "UrbanConfigurationClusterer":
        """Fit k-means (k=4) across canopy blobs from a collection of segmented tiles."""
        all_feats: List[Dict[str, float]] = []
        for mask in masks:
            _, blobs = extract_blob_features(mask)
            all_feats.extend(blobs)

        if len(all_feats) < self.n_clusters:
            return self

        X = np.array([self._feature_vector(f) for f in all_feats], dtype=np.float32)
        mean = X.mean(axis=0, keepdims=True)
        std = X.std(axis=0, keepdims=True) + 1e-6
        X_norm = (X - mean) / std

        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10)
        labels = self.kmeans.fit_predict(X_norm)

        # Name clusters using paper heuristics (Page 5: named via heuristics & inspection)
        # Largest mean area -> park, highest mean aspect ratio -> roadside,
        # highest fill ratio among remaining -> residential, last -> others
        remaining = set(range(self.n_clusters))
        cluster_stats = {}
        for cid in remaining:
            members = [all_feats[i] for i in range(len(all_feats)) if labels[i] == cid]
            cluster_stats[cid] = {
                "area": float(np.mean([m["area"] for m in members])),
                "aspect": float(np.mean([m["aspect_ratio"] for m in members])),
                "fill": float(np.mean([m["fill_ratio"] for m in members])),
            }

        park_id = max(remaining, key=lambda c: cluster_stats[c]["area"])
        remaining.remove(park_id)
        roadside_id = max(remaining, key=lambda c: cluster_stats[c]["aspect"])
        remaining.remove(roadside_id)
        residential_id = max(remaining, key=lambda c: cluster_stats[c]["fill"])
        remaining.remove(residential_id)
        others_id = next(iter(remaining))

        self.cluster_to_name = {
            park_id: "park",
            roadside_id: "roadside",
            residential_id: "residential",
            others_id: "others",
        }
        return self

    def classify_mask(self, mask: np.ndarray) -> Tuple[np.ndarray, Dict[int, str]]:
        """Assign an urban configuration label to every connected tree blob in `mask`."""
        labeled, blobs = extract_blob_features(mask)
        blob_classes: Dict[int, str] = {}
        for feat in blobs:
            blob_classes[int(feat["blob_id"])] = classify_blob_heuristic(feat)
        return labeled, blob_classes

    def label_point(
        self,
        x: float,
        y: float,
        labeled: np.ndarray,
        blob_classes: Dict[int, str],
    ) -> str:
        """Look up the urban configuration of a localized tree coordinate (x, y)."""
        h, w = labeled.shape
        ix = int(np.clip(round(x), 0, w - 1))
        iy = int(np.clip(round(y), 0, h - 1))
        bid = int(labeled[iy, ix])
        if bid in blob_classes:
            return blob_classes[bid]

        # Search small 5x5 neighborhood if peak sits just on a blob boundary
        y0, y1 = max(0, iy - 3), min(h, iy + 4)
        x0, x1 = max(0, ix - 3), min(w, ix + 4)
        patch = labeled[y0:y1, x0:x1]
        nonzero = patch[patch > 0]
        if nonzero.size > 0:
            vals, counts = np.unique(nonzero, return_counts=True)
            best_bid = int(vals[np.argmax(counts)])
            if best_bid in blob_classes:
                return blob_classes[best_bid]

        return URBAN_CONFIGS[-1]  # "others"
