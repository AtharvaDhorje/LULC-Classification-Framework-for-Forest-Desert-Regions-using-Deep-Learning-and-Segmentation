"""Full End-to-End Evaluation Suite (Table 2 Metrics + Figure 4a Resolution Robustness + Overlays)."""

import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np

from src.config import CANOPY_DATA_DIR, OUTPUT_DIR, PipelineConfig
from src.data.canopy_dataset import discover_canopy_samples, parse_yolo_boxes, split_dataset
from src.metrics import compute_dataset_metrics, match_tree_points
from src.pipeline import UrbanTreePipeline


def degrade_resolution(image: Image.Image, scale_factor: float) -> Image.Image:
    """Simulate coarser satellite resolution (e.g., 3mpp -> 5mpp -> 10mpp) via downsample+upsample."""
    if scale_factor <= 1.0:
        return image
    w, h = image.size
    small = image.resize((max(8, int(w / scale_factor)), max(8, int(h / scale_factor))), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BILINEAR)


def main(args: argparse.Namespace) -> None:
    cfg = PipelineConfig()
    pipeline = UrbanTreePipeline(config=cfg)
    samples = discover_canopy_samples(Path(args.data_dir))
    _, val_s, test_s = split_dataset(samples, seed=cfg.seed)
    eval_samples = test_s if args.split == "test" else val_s

    print(f"[Evaluate] Running end-to-end 2-stage pipeline on {len(eval_samples)} {args.split} tiles...")
    print(f"[Evaluate] Stage 1 loaded: {pipeline.stage1_loaded} | Stage 2 loaded: {pipeline.stage2_loaded}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overlays_dir = OUTPUT_DIR / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    # 1) Native resolution evaluation
    tile_results = []
    for i, (img_path, txt_path) in enumerate(eval_samples):
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            res = pipeline.predict(im_rgb)
        gt_pts, _ = parse_yolo_boxes(txt_path, cfg.tile_size)
        pred_pts = [(t["x_tile"], t["y_tile"]) for t in res["trees"]]
        tile_results.append(match_tree_points(pred_pts, gt_pts, match_radius_px=cfg.match_radius_px))

        if i < args.save_overlays:
            panel = pipeline.render_diagnostic_panel(res)
            panel.save(overlays_dir / f"sample_{i:02d}_{img_path.stem}_panel.png")

    native_metrics = compute_dataset_metrics(tile_results, mpp=cfg.default_mpp)
    print("\n=== End-to-End Test Metrics (Paper Table 2 Format) ===")
    for k, v in native_metrics.items():
        print(f"  {k:22s}: {v}")

    # 2) Resolution degradation robustness benchmark (Figure 4a)
    res_benchmark = {}
    for label, factor in [("native_1x", 1.0), ("coarse_2x", 2.0), ("coarse_4x", 4.0)]:
        r_tiles = []
        for img_path, txt_path in eval_samples[: min(40, len(eval_samples))]:
            with Image.open(img_path) as im:
                degraded = degrade_resolution(im.convert("RGB"), factor)
                res = pipeline.predict(degraded)
            gt_pts, _ = parse_yolo_boxes(txt_path, cfg.tile_size)
            pred_pts = [(t["x_tile"], t["y_tile"]) for t in res["trees"]]
            r_tiles.append(match_tree_points(pred_pts, gt_pts, match_radius_px=cfg.match_radius_px))
        res_benchmark[label] = compute_dataset_metrics(r_tiles, mpp=cfg.default_mpp)

    report = {
        "split": args.split,
        "native_metrics": native_metrics,
        "resolution_robustness": res_benchmark,
    }
    report_path = OUTPUT_DIR / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate 2-stage Urban Tree Localization pipeline")
    parser.add_argument("--data-dir", type=str, default=str(CANOPY_DATA_DIR))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--save-overlays", type=int, default=8)
    main(parser.parse_args())
