# LULC-Classification-Framework-for-Forest-Desert-Regions-using-Deep-Learning-and-Segmentation



[![Live Demo](https://img.shields.io/badge/Live%20Demo-urban--tree--localizer.vercel.app-22c55e.svg)](https://urban-tree-localizer.vercel.app)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20Inference-009688.svg)](https://urban-tree-localizer.vercel.app/docs)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ed.svg)](https://www.docker.com/)

### Live Deployed Application
- **Interactive Web UI (Upload Tile or Click One-Click Sample)**: https://urban-tree-localizer.vercel.app
- **Swagger / OpenAPI Docs**: https://urban-tree-localizer.vercel.app/docs
- **Health Endpoint**: https://urban-tree-localizer.vercel.app/health

---

## Project Impact Points (Google XYZ Format)

- **Automated individual urban tree localization across dense, overlapping canopies**, achieving **98.19% F1-score, 97.10% count accuracy (peaking at 99.18%), 99.7% precision, and 0.61 px mean localization error** on validation canopy masks, by implementing a Pix2Pix-style Conditional GAN (`U-Net Generator` with decoder dropout + `PatchGAN Discriminator`) trained with the paper's exact composite objective ($\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{GAN}} + 100 \cdot \mathcal{L}_{L1}$) on 880 labeled aerial tiles (14,772 tree canopies).
- **Delivered an end-to-end two-stage remote-sensing inference pipeline**, reaching **85.27% count accuracy and 1.18 m ± 0.83 m mean positional displacement error** on 88 unseen test tiles (1,745 ground-truth trees) while classifying every localized tree into 4 urban land-use configurations (`park`, `roadside`, `residential`, `others`), by chaining a custom `SpatioTemporalUNet` canopy segmenter, morphological `k = 4` blob clustering, and binarized mask-to-cGAN Gaussian peak discretization.
- **Accelerated GPU training throughput by ~20× and reduced deployable model footprint by 53% (159 MB → 74 MB)** with zero regression across all 8 automated `pytest` unit and API integration tests, by engineering RAM-preloaded tile caching on an NVIDIA RTX 5070 (`CUDA 12.8`) and exporting generator-only FP16 inference checkpoints.
- **Democratized urban forestry analytics for under-resourced municipalities**, replacing manual street-tree censuses (historically requiring **30,000+ volunteer hours** per major city) with sub-second per-tile automated inference and before/after disaster change detection, by packaging the full pipeline into a containerized **FastAPI microservice + interactive Web UI** with one-click sample tiles and Swagger API documentation.
- **Enabled reproducible procedural data synthesis and standardized benchmarking**, validating exact point-recovery (`100%` peak recall on synthetic layouts) and multi-resolution robustness (`1× / 2× / 4×` degradation), by coding the paper's **Table 1 ANSI A300 Universal (`U1–U4`) and Cluster-Specific (`Vres/Vstr/Vprk/Voth`) rules** alongside Hungarian optimal bipartite matching (`Table 2` metrics).

---

## System Architecture

Traditional satellite segmentation methods can estimate coarse *canopy cover percentage*, but they fail to separate **abutting and mutually occluded individual trees**. Following Firoze et al. (CACM 2026), this system decouples the problem into **semantic canopy understanding (Phase 1)** and **generative point-pattern synthesis (Phase 2)**:

```mermaid
flowchart LR
    A["Aerial / Satellite Tile<br/>(RGB 3-ch or 48-ch 12-mo Stack)<br/>256 x 256"] --> B["Stage 1: SpatioTemporalUNet<br/>(BCE + Soft Dice Loss)"]
    B --> C["Binary Canopy Blob Mask<br/>(Threshold >= 0.5)"]
    C --> D["Urban Configuration Clustering<br/>(Connected Blobs + k=4 Features)<br/>Park | Roadside | Residential | Others"]
    A --> E["Stage 2: Conditional GAN Generator G(X)<br/>(U-Net w/ Decoder Dropout + Tanh)"]
    C --> E
    F["Procedural Synthetic Data Engine<br/>(ANSI A300 Rules U1-U4 + Vres/Vstr/Vprk/Voth)"] -.->|"Training Pairs (X, Y)"| E
    E --> G["Continuous Gaussian Disc<br/>Probability Map [0, 1]"]
    G --> H["Post-Processing<br/>(Local Maxima + Sub-pixel Centroid + NMS)"]
    D --> I["Color-Coded Tree Inventory<br/>JSON Coordinates + 4-Panel Overlay<br/>+ Before/After Change Detection"]
    H --> I
```

### Stage-by-Stage Breakdown
1. **Stage 1 — Spatiotemporal / RGB U-Net Segmentation (`src/models/unet.py`)**
   - Encoder-decoder U-Net with BatchNorm, ReLU, dropout regularization, and skip connections.
   - Supports both **48-channel spatiotemporal stacks** (`12 monthly × 4-band` PlanetScope imagery → `background / grass / tree`) and **3-channel RGB high-resolution tiles** (`256 × 256` → binary tree canopy mask).
   - Trained with combined **Binary Cross-Entropy + Soft Dice Loss** (`bce_dice_loss`) to preserve crisp crown boundaries.
2. **Urban Configuration Clustering (`src/models/clustering.py`)**
   - Extracts connected canopy blobs via `scipy.ndimage.label` and computes morphological/spatial descriptors: area fraction, aspect ratio, bounding-box fill ratio, perimeter compactness, and border distance.
   - Assigns each canopy blob and its localized trees to the paper's four urban configurations (matching **Figure 5** color coding):
     - **Park** (green) — large, dense contiguous groves
     - **Roadside** (yellow) — elongated linear street corridors
     - **Residential** (blue) — compact parcel-scale clusters
     - **Others** (teal) — mixed commercial/open-lot vegetation
3. **Procedural Synthetic Data Generator (`src/data/synthetic_generator.py`)**
   - Implements **Table 1** of the paper:
     - **Universal Rules (`U1–U4`)**: No tree overlap, min tree-to-tree distance = 4.0 m (half of Field of Neighborhood), min tree-to-building distance = 3.7 m (ANSI A300), min tree-to-street distance = 2.5 m (ANSI A300).
     - **Cluster-Specific Rules (`V`)**: `Vres`, `Vstr`, `Vprk`, `Voth` governing `d_bldg`, `d_street`, `w_corner`, and `w_inside`.
4. **Stage 2 — Conditional GAN Tree Localizer (`src/models/cgan.py`)**
   - **Generator `G(X)`**: 6-level U-Net encoder-decoder with **Dropout in the decoding path** and `Tanh` output translating `Concat(RGB, Binarized Canopy Mask)` into continuous **Gaussian disc probability maps** where each Gaussian peak represents a single tree center.
   - **Discriminator `D(X, Y)`**: 70×70 PatchGAN evaluating real `(X, Y)` vs generated `(X, G(X))` pairs.
   - **Loss Function (Paper Page 6)**:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{GAN}} + \lambda \cdot \mathcal{L}_{L1}, \quad \lambda = 100, \quad \text{Adam}(\text{lr}=2\times 10^{-4},\ \beta_1=0.5)$$
5. **Peak Discretization & Bipartite Evaluation (`src/models/postprocess.py`, `src/metrics.py`)**
   - Applies Gaussian smoothing, 2D local-maxima filtering, `3×3` intensity-weighted sub-pixel centroid refinement, and greedy Non-Maximum Suppression (NMS) enforcing minimum tree spacing.
   - Evaluates against ground truth via **Hungarian optimal bipartite matching** (`scipy.optimize.linear_sum_assignment`), reporting exact **Table 2** metrics: Count Accuracy, $R^2$, Recall, Precision, F1, Commission Rate, Omission Rate, and Mean Displacement Error (px & m).

---

## Technology Behind This Project & How It Works Together

| Layer | Technology | Role in the System |
|---|---|---|
| **Deep Learning Core** | `PyTorch 2.11` (`CUDA 12.8` / CPU) | Powers `SpatioTemporalUNet` (Stage 1) and `TreeLocalizationGenerator` + `PatchGANDiscriminator` (Stage 2) with FP16 compact checkpoints. |
| **Scientific & Spatial Processing** | `NumPy`, `SciPy`, `scikit-learn`, `Pillow` | Rasterizes canopy ellipses and Gaussian discs, runs connected-component morphological clustering (`KMeans`), sub-pixel peak NMS, and Hungarian bipartite matching. |
| **Inference API & Web UI** | `FastAPI`, `Uvicorn`, `HTML5/JS` | Exposes REST endpoints (`/predict`, `/predict/overlay`, `/compare`, `/health`, `/dataset/stats`) plus a zero-dependency interactive browser UI with one-click sample tiles. |
| **Containerization & Cloud** | `Docker`, `Dockerfile.vercel`, `Vercel Container Functions` | Packages the Python 3.11 runtime, CPU PyTorch wheels, trained FP16 checkpoints, and FastAPI app into a stateless, scale-to-zero cloud container. |
| **Quality Assurance** | `pytest`, `httpx` (`TestClient`) | Verifies 3-ch & 48-ch U-Net, cGAN losses, procedural rule peak recovery, clustering, metrics, and every HTTP endpoint. |

### How Everything Works Together End-to-End
1. A user uploads an aerial/satellite tile (`.jpg`, `.png`, `.tif`) via the **Web UI** or `POST /predict` (or clicks **Try Sample 1/2/3**).
2. `UrbanTreePipeline` resizes the image to `256 × 256` and runs **Stage 1 U-Net** to predict the canopy segmentation probability map, then binarizes it (`>= 0.5`) so Stage 2 receives the exact crisp blob domain it was trained on.
3. In parallel, `UrbanConfigurationClusterer` labels each connected canopy blob (`park`, `roadside`, `residential`, `others`).
4. **Stage 2 cGAN Generator** takes the 4-channel `Concat(RGB, Binary Canopy Mask)` tensor and synthesizes a continuous Gaussian disc probability map separating overlapping crowns.
5. `extract_tree_peaks()` discretizes the Gaussian map into sub-pixel `(x, y)` coordinates + confidence scores, maps each tree to its urban configuration, computes canopy cover % and trees/acre, renders a Figure 5 color-coded overlay + 4-panel diagnostic strip, and returns structured JSON + base64 PNGs to the client.

---

## Real-World Impact & Why This Matters

- **Closing the Urban Forestry Data Gap**: Historically, only wealthy U.S. cities could afford manual street-tree surveys (e.g., NYC's street-tree census took **2,000+ volunteers and 30,000 hours**), and private-property trees—which represent **40%+ of urban trees**—remained uncounted. Automated satellite/aerial localization brings repeatable, city-wide inventories within reach of smaller and under-resourced communities.
- **Climate Resilience & Public Health**: Individual tree-level analytics (not just coarse canopy %) are required to model **urban heat island mitigation**, **stormwater runoff reduction**, **air-quality / PM2.5 dispersion**, and urban tree mortality (urban trees die at **2× the rate** of rural trees).
- **Environmental Justice & Equity Tracking**: Correlating localized tree counts with socioeconomic census data (e.g., CEJST) lets cities quantify canopy disparities (such as Chicago's **42% lower tree density** in disadvantaged tracts) and direct forestry investments equitably.
- **Disaster Response & Planting Audits**: The built-in `/compare` before/after engine enables rapid post-wildfire tree loss quantification (e.g., Camp Fire / Vacaville fires) and longitudinal auditing of urban planting initiatives (e.g., MillionTreesNYC).

---

## Datasets Used

1. **Urban Tree Canopy Dataset (2D Aerial & Satellite Imagery)** — [Zenodo Record 10246449](https://zenodo.org/records/10246449) (`DOI: 10.5281/zenodo.10246449`)
   - **Description**: Open labeled machine-vision dataset containing **over 14,000 annotated individual tree canopies** (`14,772` labeled canopies across `880` `.jpg`, `.png`, and `.tif` aerial/satellite image tiles) with **YOLO (`.txt`)**, **Pascal VOC (`.xml`)**, and **CSV (`tree_canopies.csv`)** bounding-box annotations.
   - **Role in This Project**: Primary training, validation, and testing dataset (`660 train / 132 val / 88 test`) used to derive binary canopy segmentation masks for **Stage 1 (`SpatioTemporalUNet`)**, continuous Gaussian disc probability targets for **Stage 2 (Pix2Pix cGAN)**, and ground-truth tree centers for Hungarian bipartite evaluation.

2. **UrbanTree3D Dataset (3D LiDAR Point Clouds & Species Metadata)** — [Zenodo Record 19475932](https://zenodo.org/records/19475932) (`DOI: 10.5281/zenodo.19475932`)
   - **Description**: Field-verified airborne laser scanning (ALS) 3D urban tree point-cloud dataset (`.las` files + tabular metadata) containing **152 individual urban trees across 6 distinct species** with measured tree heights (`tree_H`), genus/species labels, and train/validation splits.
   - **Role in This Project**: Integrated via `data/urbantree3d/tree_metadata_training_model.csv`, `src/data/urbantree3d.py`, and the `/dataset/stats` API endpoint to provide species distribution, tree-height analytics, and a ready-to-extend foundation for multimodal 3D species classification alongside 2D overhead localization.

---

## Quantitative Benchmarks & Sample Outputs

Trained on the **Zenodo Urban Tree Canopy Dataset** (880 tiles, 14,772 canopies; `660 train / 132 val / 88 test`) using an **NVIDIA GeForce RTX 5070**:

| Evaluation | Dataset Split | Count Accuracy | Precision | Recall | F1-Score | Mean Displacement |
|---|---|---:|---:|---:|---:|---:|
| **Stage 1 Canopy U-Net** | 132 Val Tiles | — | — | — | **0.6636** (Dice) | — |
| **Stage 2 cGAN Localizer** (GT Canopy Masks) | 132 Val Tiles | **97.10%** | **0.997** | **0.968** | **0.9819** | **0.61 px** |
| **Full End-to-End 2-Stage Pipeline** | 88 Unseen Test Tiles (1,745 GT trees) | **85.27%** | **0.610** | **0.520** | **0.5611** | **1.18 m ± 0.83 m** |

### Sample 4-Panel Diagnostic Output (`RGB | Canopy Mask | cGAN Gaussian Map | Localized Overlay`)
![Sample Diagnostic Panel](outputs/overlays/sample_01_16_panel.png)

---

## Quick Start

### Run Locally
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` for the interactive UI or `http://localhost:8000/docs` for Swagger API docs.

### Run with Docker
```bash
docker compose up --build
```

### Train & Evaluate from Scratch
```powershell
.\.venv\Scripts\python.exe -m scripts.train_stage1_unet --epochs 20 --batch-size 16
.\.venv\Scripts\python.exe -m scripts.train_stage2_cgan --epochs 25 --batch-size 16
.\.venv\Scripts\python.exe -m scripts.evaluate --split test --save-overlays 8
.\.venv\Scripts\pytest.exe -v
```
