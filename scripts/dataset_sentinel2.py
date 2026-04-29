import os
import glob
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import rasterio
except Exception:
    rasterio = None


def _read_band(path):
    if rasterio is None:
        raise RuntimeError('rasterio is required to read Sentinel-2 files (add to requirements).')
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
    return arr


class Sentinel2Dataset(Dataset):
    """Simple Sentinel-2 loader with temporal stacking.

    Expected directory layout (one convenient convention):
      root/<split>/<scene_id>/<timestamp>_<BAND>.tif
    Example:
      dataset/train/scene_001/2020-01-01_B02.tif
      dataset/train/scene_001/2020-01-01_B03.tif
      dataset/train/scene_001/2020-02-01_B02.tif

    The dataset will select up to `num_timesteps` timestamps per scene (evenly spaced)
    and stack the requested `bands` in time order producing a tensor shape
    (C=num_timesteps*len(bands), H, W).
    """

    def __init__(self, root_dir: str, split: str = 'train', bands: Optional[List[str]] = None,
                 num_timesteps: int = 12, img_size: Optional[int] = None):
        self.root = os.path.join(root_dir, split)
        self.num_timesteps = int(num_timesteps)
        self.bands = bands or ['B02', 'B03', 'B04', 'B08']  # blue, green, red, nir
        self.img_size = img_size

        # scenes are subdirectories in split
        self.scenes = sorted([p for p in glob.glob(os.path.join(self.root, '*')) if os.path.isdir(p)])
        if len(self.scenes) == 0:
            raise FileNotFoundError(f'No scene subdirectories found in {self.root}')

    def __len__(self):
        return len(self.scenes)

    def _collect_timestamps(self, scene_dir: str):
        # find files matching *_B02.tif and infer timestamps
        pattern = os.path.join(scene_dir, f'*_{self.bands[0]}.tif')
        files = sorted(glob.glob(pattern))
        timestamps = [os.path.basename(f).replace(f'_{self.bands[0]}.tif', '') for f in files]
        return timestamps

    def _read_timestamp_stack(self, scene_dir: str, timestamp: str):
        band_arrays = []
        for b in self.bands:
            p = os.path.join(scene_dir, f'{timestamp}_{b}.tif')
            if not os.path.exists(p):
                raise FileNotFoundError(f'Missing band file {p}')
            arr = _read_band(p)
            band_arrays.append(arr)

        # stack as (B, H, W)
        stack = np.stack(band_arrays, axis=0)
        return stack

    def __getitem__(self, idx: int):
        scene = self.scenes[idx]
        timestamps = self._collect_timestamps(scene)
        if len(timestamps) == 0:
            raise RuntimeError(f'No timestamps found for scene {scene}')

        # choose evenly spaced timestamps up to num_timesteps
        if len(timestamps) <= self.num_timesteps:
            chosen = timestamps
        else:
            indices = np.linspace(0, len(timestamps) - 1, self.num_timesteps).astype(int)
            chosen = [timestamps[i] for i in indices]

        per_time = []
        for ts in chosen:
            per_time.append(self._read_timestamp_stack(scene, ts))

        # per_time -> list of (B, H, W) arrays -> stack to (T*B, H, W)
        arr = np.concatenate(per_time, axis=0)

        # Normalize: Sentinel-2 often stored as uint16 scaled by 10000; clamp and scale if needed
        if arr.dtype == np.float32 or arr.dtype == np.float64:
            # attempt heuristic scaling if values look large
            if arr.max() > 1000:
                arr = arr / 10000.0
        else:
            arr = arr.astype(np.float32) / 10000.0

        # Optionally resize (not implemented robustly); assume consistent sizes
        # Convert to torch tensor
        x = torch.from_numpy(arr.astype(np.float32))

        sample = {'x_ms': x, 'id': os.path.basename(scene)}

        # optional segmentation mask (expects scene/<mask>.png or *_mask.tif)
        mask_glob = glob.glob(os.path.join(scene, '*_mask.*'))
        if mask_glob:
            # read first mask
            if rasterio is None:
                raise RuntimeError('rasterio required to read segmentation masks')
            m = _read_band(mask_glob[0])
            sample['seg'] = torch.from_numpy(m.astype(np.int64))

        return sample
