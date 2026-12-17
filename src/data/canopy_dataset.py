"""PyTorch Dataset for the downloaded Urban Tree Canopy Dataset (Zenodo 10246449).

Loads aerial/satellite RGB tiles (.jpg, .png, .tif) alongside YOLO bounding-box
annotations (.txt) and derives:
  - Resized 256x256 RGB tensor (Stage 1 & Stage 2 conditioning)
  - Binary canopy segmentation mask (Stage 1 ground truth)
  - Continuous Gaussian disc probability map (Stage 2 cGAN target Y)
  - Exact tree center coordinates in 256x256 pixel space (Evaluation ground truth)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.synthetic_generator import render_gaussian_map

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def discover_canopy_samples(data_dir: Path) -> List[Tuple[Path, Path]]:
    """Find all (image_path, yolo_txt_path) pairs inside data_dir."""
    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(data_dir.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        txt_path = img_path.with_suffix(".txt")
        if txt_path.exists():
            pairs.append((img_path, txt_path))
    return pairs


def parse_yolo_boxes(txt_path: Path, tile_size: int) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float, float, float]]]:
    """Parse normalized YOLO lines `cls cx cy w h` into pixel centers and boxes."""
    points: List[Tuple[float, float]] = []
    boxes: List[Tuple[float, float, float, float]] = []
    text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return points, boxes

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, cx_n, cy_n, w_n, h_n = map(float, parts[:5])
        cx = np.clip(cx_n * tile_size, 0.0, tile_size - 1.0)
        cy = np.clip(cy_n * tile_size, 0.0, tile_size - 1.0)
        w = max(2.0, w_n * tile_size)
        h = max(2.0, h_n * tile_size)
        points.append((float(cx), float(cy)))
        boxes.append((float(cx), float(cy), float(w), float(h)))
    return points, boxes


def boxes_to_canopy_mask(
    boxes: List[Tuple[float, float, float, float]],
    tile_size: int,
) -> np.ndarray:
    """Rasterize tree canopy bounding boxes as soft elliptical canopy blobs."""
    mask = np.zeros((tile_size, tile_size), dtype=np.float32)
    if not boxes:
        return mask
    yy, xx = np.ogrid[:tile_size, :tile_size]
    for cx, cy, w, h in boxes:
        rx = max(2.0, 0.48 * w)
        ry = max(2.0, 0.48 * h)
        ellipse = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        mask[ellipse <= 1.0] = 1.0
    return mask


def load_rgb_tile(img_path: Path, tile_size: int) -> np.ndarray:
    """Load an image (.jpg/.png/.tif) as float32 RGB array in [0, 1] of shape (H, W, 3)."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im = im.resize((tile_size, tile_size), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr


class UrbanTreeCanopyDataset(Dataset):
    """Dataset yielding RGB tiles, canopy masks, Gaussian disc targets, and GT points."""

    def __init__(
        self,
        samples: List[Tuple[Path, Path]],
        tile_size: int = 256,
        sigma: float = 3.5,
        augment: bool = False,
        preload: bool = True,
    ) -> None:
        self.samples = samples
        self.tile_size = tile_size
        self.sigma = sigma
        self.augment = augment
        self._cache: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, float]]]]] = None
        if preload:
            self._cache = []
            for img_path, txt_path in samples:
                rgb = load_rgb_tile(img_path, self.tile_size)
                points, boxes = parse_yolo_boxes(txt_path, self.tile_size)
                canopy_mask = boxes_to_canopy_mask(boxes, self.tile_size)
                gaussian_map = render_gaussian_map(points, self.tile_size, self.tile_size, sigma=self.sigma)
                self._cache.append((rgb, canopy_mask, gaussian_map, points))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        img_path, txt_path = self.samples[idx]
        if self._cache is not None:
            rgb, canopy_mask, gaussian_map, points = self._cache[idx]
            rgb = rgb.copy()
            canopy_mask = canopy_mask.copy()
            gaussian_map = gaussian_map.copy()
            points = list(points)
        else:
            rgb = load_rgb_tile(img_path, self.tile_size)
            points, boxes = parse_yolo_boxes(txt_path, self.tile_size)
            canopy_mask = boxes_to_canopy_mask(boxes, self.tile_size)
            gaussian_map = render_gaussian_map(points, self.tile_size, self.tile_size, sigma=self.sigma)

        if self.augment:
            # Random horizontal flip
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                canopy_mask = np.ascontiguousarray(canopy_mask[:, ::-1])
                gaussian_map = np.ascontiguousarray(gaussian_map[:, ::-1])
                points = [(self.tile_size - 1.0 - x, y) for x, y in points]
            # Random vertical flip
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[::-1, :, :])
                canopy_mask = np.ascontiguousarray(canopy_mask[::-1, :])
                gaussian_map = np.ascontiguousarray(gaussian_map[::-1, :])
                points = [(x, self.tile_size - 1.0 - y) for x, y in points]
            # Random 90-degree rotation
            k = int(np.random.randint(0, 4))
            if k > 0:
                rgb = np.ascontiguousarray(np.rot90(rgb, k))
                canopy_mask = np.ascontiguousarray(np.rot90(canopy_mask, k))
                gaussian_map = np.ascontiguousarray(np.rot90(gaussian_map, k))
                for _ in range(k):
                    points = [(y, self.tile_size - 1.0 - x) for x, y in points]
            # Mild brightness/contrast jitter on RGB only
            gain = float(np.random.uniform(0.9, 1.1))
            bias = float(np.random.uniform(-0.04, 0.04))
            rgb = np.clip(rgb * gain + bias, 0.0, 1.0)

        return {
            "image": torch.from_numpy(rgb.transpose(2, 0, 1)),                # (3, H, W) in [0, 1]
            "canopy_mask": torch.from_numpy(canopy_mask[None, :, :]),         # (1, H, W) in {0, 1}
            "gaussian_map": torch.from_numpy(gaussian_map[None, :, :]),       # (1, H, W) in [0, 1]
            "num_trees": len(points),
            "sample_id": img_path.stem,
            "image_path": str(img_path),
        }


def split_dataset(
    samples: List[Tuple[Path, Path]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """Deterministic train / val / test split."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    rng.shuffle(indices)
    n_test = max(1, int(len(samples) * test_ratio))
    n_val = max(1, int(len(samples) * val_ratio))
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]
    return (
        [samples[i] for i in train_idx],
        [samples[i] for i in val_idx],
        [samples[i] for i in test_idx],
    )
