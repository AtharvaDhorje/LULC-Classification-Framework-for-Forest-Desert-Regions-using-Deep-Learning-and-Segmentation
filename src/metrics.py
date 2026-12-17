"""Evaluation metrics matching Table 2 & Page 6 of Firoze et al. (CACM 2026).

Computes optimal Hungarian bipartite matching between predicted tree points P_j
and ground-truth tree points GT_i within a distance tolerance:
  - Count Accuracy & R^2
  - Mean & Std Localization Displacement Error (pixels and meters)
  - Recall, Precision, F1-score
  - Commission Rate (FP / |P|) and Omission Rate (FN / |GT|)
"""

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_tree_points(
    pred_points: Sequence[Tuple[float, float]],
    gt_points: Sequence[Tuple[float, float]],
    match_radius_px: float = 12.0,
) -> Dict[str, object]:
    """Perform Hungarian bipartite matching between predicted and ground-truth trees."""
    n_pred = len(pred_points)
    n_gt = len(gt_points)

    if n_pred == 0 or n_gt == 0:
        return {
            "count_gt": n_gt,
            "count_pred": n_pred,
            "matches": 0,
            "fp": n_pred,
            "fn": n_gt,
            "displacements_px": [],
        }

    pred_arr = np.asarray(pred_points, dtype=np.float64)
    gt_arr = np.asarray(gt_points, dtype=np.float64)
    diff = pred_arr[:, None, :] - gt_arr[None, :, :]
    dist_matrix = np.sqrt((diff**2).sum(axis=-1))

    # Cap invalid pairs above threshold so Hungarian prefers valid matches
    large_cost = match_radius_px * 1e3
    cost = np.where(dist_matrix <= match_radius_px, dist_matrix, large_cost)
    row_ind, col_ind = linear_sum_assignment(cost)

    displacements: List[float] = []
    for r, c in zip(row_ind, col_ind):
        d = float(dist_matrix[r, c])
        if d <= match_radius_px:
            displacements.append(d)

    matches = len(displacements)
    return {
        "count_gt": n_gt,
        "count_pred": n_pred,
        "matches": matches,
        "fp": n_pred - matches,
        "fn": n_gt - matches,
        "displacements_px": displacements,
    }


def compute_dataset_metrics(
    tile_results: List[Dict[str, object]],
    mpp: float = 0.3125,
) -> Dict[str, float]:
    """Aggregate per-tile matching results into paper Table 2 validation metrics."""
    total_gt = sum(int(r["count_gt"]) for r in tile_results)
    total_pred = sum(int(r["count_pred"]) for r in tile_results)
    total_matches = sum(int(r["matches"]) for r in tile_results)
    total_fp = sum(int(r["fp"]) for r in tile_results)
    total_fn = sum(int(r["fn"]) for r in tile_results)

    all_disp_px: List[float] = []
    gt_counts = []
    pred_counts = []
    for r in tile_results:
        all_disp_px.extend(r["displacements_px"])
        gt_counts.append(float(r["count_gt"]))
        pred_counts.append(float(r["count_pred"]))

    recall = total_matches / max(total_gt, 1)
    precision = total_matches / max(total_pred, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-8)
    commission_rate = total_fp / max(total_pred, 1)
    omission_rate = total_fn / max(total_gt, 1)
    count_accuracy = max(0.0, 1.0 - abs(total_pred - total_gt) / max(total_gt, 1))

    mean_disp_px = float(np.mean(all_disp_px)) if all_disp_px else 0.0
    std_disp_px = float(np.std(all_disp_px)) if all_disp_px else 0.0

    # R^2 between per-tile GT count and predicted count
    gt_arr = np.asarray(gt_counts, dtype=np.float64)
    pred_arr = np.asarray(pred_counts, dtype=np.float64)
    ss_res = float(np.sum((gt_arr - pred_arr) ** 2))
    ss_tot = float(np.sum((gt_arr - gt_arr.mean()) ** 2)) if gt_arr.size > 1 else 0.0
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-8 else 0.0

    return {
        "num_tiles": len(tile_results),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "matches": total_matches,
        "count_accuracy": round(count_accuracy, 4),
        "r2": round(r2, 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "commission_rate": round(commission_rate, 4),
        "omission_rate": round(omission_rate, 4),
        "mean_displacement_px": round(mean_disp_px, 3),
        "std_displacement_px": round(std_disp_px, 3),
        "mean_displacement_m": round(mean_disp_px * mpp, 3),
        "std_displacement_m": round(std_disp_px * mpp, 3),
    }
