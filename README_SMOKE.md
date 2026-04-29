Sentinel-2 smoke run

Quick steps to run a smoke training session (assumes data already organized):

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Arrange Sentinel-2 tiles per scene:

```
dataset/train/<scene_id>/<timestamp>_B02.tif
dataset/train/<scene_id>/<timestamp>_B03.tif
dataset/train/<scene_id>/<timestamp>_B04.tif
dataset/train/<scene_id>/<timestamp>_B08.tif
```

3. Run smoke trainer:

```bash
python train_smoke.py --root dataset --split train --timesteps 6 --epochs 1 --batch 1
```

Notes:
- The loader is minimal and expects consistent tile sizes and filenames. For production use, add resampling, cloud masking, and SR processing.
- Use small timesteps and batch size for quick CPU runs.
