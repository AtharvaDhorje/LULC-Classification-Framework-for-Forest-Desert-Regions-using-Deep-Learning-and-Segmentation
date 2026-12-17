"""Optional UrbanTree3D LiDAR Dataset metadata loader (Zenodo 19475932).

Provides species distribution, height statistics, and train/val split summaries
for the 152 field-verified urban trees across 6 species included in the workspace.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


def load_urbantree3d_summary(csv_path: Path) -> Dict[str, object]:
    """Load and summarize tree_metadata_training_model.csv."""
    if not csv_path.exists():
        return {"available": False, "path": str(csv_path)}

    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    species_counts = Counter(r["species"] for r in rows)
    split_counts = Counter(r["train_val"] for r in rows)
    heights_by_species: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        try:
            heights_by_species[r["species"]].append(float(r["tree_H"]))
        except (KeyError, ValueError):
            pass

    species_stats = {
        sp: {
            "count": species_counts[sp],
            "mean_height_m": round(sum(hs) / len(hs), 2) if hs else 0.0,
            "min_height_m": round(min(hs), 2) if hs else 0.0,
            "max_height_m": round(max(hs), 2) if hs else 0.0,
        }
        for sp, hs in sorted(heights_by_species.items())
    }

    return {
        "available": True,
        "total_trees": len(rows),
        "num_species": len(species_counts),
        "splits": dict(split_counts),
        "species": species_stats,
    }
