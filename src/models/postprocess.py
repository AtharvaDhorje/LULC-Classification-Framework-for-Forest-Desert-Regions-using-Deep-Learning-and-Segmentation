"""Post-processing: Peak detection and NMS on Gaussian disc probability maps."""

from typing import Dict, List, Optional
import numpy as np
from scipy import ndimage


def extract_tree_peaks(
    gaussian_map: np.ndarray,
    threshold: float = 0.25,
    min_distance: int = 7,
    canopy_mask: Optional[np.ndarray] = None,
    mask_threshold: float = 0.2,
) -> List[Dict[str, float]]:
    """Discretize a continuous [0, 1] Gaussian disc map into individual tree coordinates.

    Uses local maximum filtering + sub-pixel centroid refinement + greedy NMS
    enforcing minimum tree separation (Universal Rule U1/U2).
    """
    hmap = np.asarray(gaussian_map, dtype=np.float32)
    if hmap.ndim == 3:
        hmap = hmap[0]

    # Mild Gaussian smoothing suppresses single-pixel GAN artifacts
    smooth = ndimage.gaussian_filter(hmap, sigma=1.0)
    size = max(3, 2 * (min_distance // 2) + 1)
    local_max = ndimage.maximum_filter(smooth, size=size, mode="constant", cval=0.0)
    is_peak = (smooth == local_max) & (smooth >= threshold)

    if canopy_mask is not None:
        cmask = np.asarray(canopy_mask, dtype=np.float32)
        if cmask.ndim == 3:
            cmask = cmask[0]
        # Dilate canopy mask slightly so boundary trees are not dropped
        dilated = ndimage.binary_dilation(cmask >= mask_threshold, iterations=2)
        is_peak &= dilated

    ys, xs = np.where(is_peak)
    if ys.size == 0:
        return []

    scores = smooth[ys, xs]
    order = np.argsort(-scores)
    h, w = hmap.shape

    kept: List[Dict[str, float]] = []
    min_d2 = float(min_distance * min_distance)

    for idx in order:
        iy, ix = int(ys[idx]), int(xs[idx])
        conf = float(np.clip(hmap[iy, ix], 0.0, 1.0))

        # Sub-pixel refinement via 3x3 intensity-weighted centroid
        y0, y1 = max(0, iy - 1), min(h, iy + 2)
        x0, x1 = max(0, ix - 1), min(w, ix + 2)
        patch = np.maximum(smooth[y0:y1, x0:x1], 0.0)
        total = float(patch.sum())
        if total > 1e-6:
            py, px = np.mgrid[y0:y1, x0:x1]
            cx = float((px * patch).sum() / total)
            cy = float((py * patch).sum() / total)
        else:
            cx, cy = float(ix), float(iy)

        # Greedy NMS distance check
        too_close = False
        for prev in kept:
            if (cx - prev["x"]) ** 2 + (cy - prev["y"]) ** 2 < min_d2:
                too_close = True
                break
        if not too_close:
            kept.append({"x": round(cx, 2), "y": round(cy, 2), "confidence": round(conf, 4)})

    return kept
