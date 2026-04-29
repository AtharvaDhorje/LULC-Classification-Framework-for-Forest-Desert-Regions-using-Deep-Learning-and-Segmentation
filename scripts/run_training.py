#!/usr/bin/env python
"""
Execute enhanced training on the two-phase tree detection model.
Runs 30 epochs of Phase 1 (U-Net) and 15 epochs of Phase 2 (cGAN).
"""

import subprocess
import sys
import time

print("=" * 60)
print("Enhanced Tree Detection Training")
print("=" * 60)
print(f"Python: {sys.executable}")
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Run jupyter nbconvert to execute the notebook
cmd = [
    sys.executable, "-m", "jupyter", "nbconvert",
    "--to", "notebook",
    "--execute",
    "--ExecutePreprocessor.timeout=3600",
    "--output", "urban_tree_two_phase_pipeline_trained.ipynb",
    "urban_tree_two_phase_pipeline.ipynb"
]

print(f"Running: {' '.join(cmd)}\n")

try:
    result = subprocess.run(cmd, capture_output=False, text=True)
    elapsed = time.time()
    
    if result.returncode == 0:
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f"Output notebook: urban_tree_two_phase_pipeline_trained.ipynb")
    else:
        print("\n" + "=" * 60)
        print(f"TRAINING FAILED with return code {result.returncode}")
        print("=" * 60)
        
except KeyboardInterrupt:
    print("\n[INTERRUPTED] Training interrupted by user")
except Exception as e:
    print(f"\n[ERROR] {type(e).__name__}: {e}")
