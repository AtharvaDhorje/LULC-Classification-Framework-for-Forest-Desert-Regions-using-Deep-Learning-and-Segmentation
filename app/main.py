"""FastAPI Inference Service for Urban Tree Localization (Firoze et al., CACM 2026).

Endpoints:
  - GET  /                : Interactive browser UI for uploading tiles and viewing overlays
  - GET  /health          : Model & device status
  - POST /predict         : Upload a tile -> JSON tree coordinates, categories, metrics, + base64 overlay PNG
  - POST /predict/overlay : Upload a tile -> PNG image response (overlay or 4-panel diagnostic strip)
  - POST /compare         : Upload before & after tiles -> change-detection analytics + side-by-side overlay
  - GET  /dataset/stats   : Summary of local Zenodo canopy & UrbanTree3D datasets
"""

import io
from functools import lru_cache
from typing import Optional
from fastapi import FastAPI, File, Query, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, Response
from PIL import Image, UnidentifiedImageError

from src.config import CANOPY_DATA_DIR, ROOT_DIR, URBANTREE3D_DIR
from src.data.canopy_dataset import discover_canopy_samples
from src.data.urbantree3d import load_urbantree3d_summary
from src.pipeline import UrbanTreePipeline, pil_to_base64_png

SAMPLE_TILES_DIR = ROOT_DIR / "sample_tiles"

app = FastAPI(
    title="Urban Tree Localization API (Firoze et al., CACM 2026)",
    description=(
        "Two-stage Generative AI pipeline (U-Net Canopy Segmentation + "
        "Urban Configuration Clustering + Conditional GAN Tree Localization) "
        "implementing DOI:10.1145/3762636."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_pipeline() -> UrbanTreePipeline:
    return UrbanTreePipeline()


def _read_upload_image(upload: UploadFile) -> Image.Image:
    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or corrupt image: {exc}") from exc


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Urban Tree Localization — Generative AI (CACM 2026)</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8; --accent: #22c55e; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .wrap { max-width: 1120px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; }
    p.sub { margin: 0 0 20px; color: var(--muted); font-size: 0.95rem; }
    .card { background: var(--card); border-radius: 12px; padding: 20px; margin-bottom: 18px; border: 1px solid #334155; }
    .row { display: flex; gap: 16px; flex-wrap: wrap; align-items: end; }
    label { display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 4px; }
    input[type=file], input[type=number] { background: #0f172a; color: var(--text); border: 1px solid #475569; border-radius: 8px; padding: 8px 10px; }
    button { background: var(--accent); color: #052e16; font-weight: 700; border: none; border-radius: 8px; padding: 10px 18px; cursor: pointer; }
    button:hover { filter: brightness(1.08); }
    .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 14px; }
    .stat { background: #0f172a; border-radius: 10px; padding: 12px; border: 1px solid #334155; }
    .stat .val { font-size: 1.4rem; font-weight: 700; color: var(--accent); }
    .stat .lbl { font-size: 0.78rem; color: var(--muted); }
    .legend { display: flex; gap: 14px; flex-wrap: wrap; margin: 12px 0; font-size: 0.85rem; }
    .dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
    img.result { max-width: 100%; border-radius: 8px; border: 1px solid #475569; margin-top: 10px; }
    pre { background: #0f172a; padding: 12px; border-radius: 8px; max-height: 240px; overflow: auto; font-size: 0.8rem; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Where Are the City Trees? — Generative AI Urban Tree Localizer</h1>
    <p class="sub">Implementation of Firoze et al. (Communications of the ACM, Vol. 69, Issue 4, 2026) — Stage 1 U-Net Segmentation + Stage 2 cGAN Point Localization</p>
    <div class="card">
      <div class="row">
        <div>
          <label>Aerial / Satellite Tile (.jpg, .png, .tif)</label>
          <input id="file" type="file" accept="image/*,.tif,.tiff" />
        </div>
        <div>
          <label>Peak Threshold</label>
          <input id="thresh" type="number" step="0.05" min="0.05" max="0.95" value="0.60" style="width:95px" />
        </div>
        <div>
          <label>Min Distance (px)</label>
          <input id="mindist" type="number" step="1" min="3" max="30" value="7" style="width:95px" />
        </div>
        <div>
          <label>Resolution (m/px)</label>
          <input id="mpp" type="number" step="0.05" min="0.05" max="30" value="0.3125" style="width:105px" />
        </div>
        <button onclick="runPredict()">Localize Trees</button>
        <button style="background:#38bdf8;color:#082f49" onclick="runSample('sample_1.jpg')">Try Sample 1</button>
        <button style="background:#38bdf8;color:#082f49" onclick="runSample('sample_2.jpg')">Try Sample 2</button>
        <button style="background:#38bdf8;color:#082f49" onclick="runSample('sample_3.jpg')">Try Sample 3</button>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:#2ecc71"></i>Park</span>
        <span><i class="dot" style="background:#f1c40f"></i>Roadside</span>
        <span><i class="dot" style="background:#3498db"></i>Residential</span>
        <span><i class="dot" style="background:#1abc9c"></i>Others</span>
      </div>
    </div>
    <div id="out" class="card" style="display:none">
      <div class="stats" id="stats"></div>
      <h3 style="margin:16px 0 6px">4-Panel Diagnostic View (RGB | Canopy Mask | cGAN Gaussian Map | Localized Overlay)</h3>
      <img id="panel" class="result" />
      <h3 style="margin:16px 0 6px">JSON Response (First 30 Trees)</h3>
      <pre id="json"></pre>
    </div>
  </div>
  <script>
    async function runSample(name) {
      const res = await fetch('/samples/' + name);
      if (!res.ok) { alert('Sample tile unavailable'); return; }
      const blob = await res.blob();
      const file = new File([blob], name, { type: 'image/jpeg' });
      await submitFile(file);
    }
    async function runPredict() {
      const f = document.getElementById('file').files[0];
      if (!f) { alert('Please select an aerial/satellite image tile or click a Try Sample button.'); return; }
      await submitFile(f);
    }
    async function submitFile(f) {
      const fd = new FormData();
      fd.append('file', f);
      const t = document.getElementById('thresh').value;
      const d = document.getElementById('mindist').value;
      const m = document.getElementById('mpp').value;
      const resp = await fetch(`/predict?threshold=${t}&min_distance=${d}&mpp=${m}&include_panel=true`, { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok) { alert(data.detail || 'Prediction failed'); return; }
      document.getElementById('out').style.display = 'block';
      document.getElementById('stats').innerHTML = `
        <div class="stat"><div class="val">${data.tree_count}</div><div class="lbl">Localized Trees</div></div>
        <div class="stat"><div class="val">${data.canopy_cover_pct}%</div><div class="lbl">Canopy Cover</div></div>
        <div class="stat"><div class="val">${data.trees_per_acre}</div><div class="lbl">Trees / Acre</div></div>
        <div class="stat"><div class="val">${data.category_counts.park}</div><div class="lbl">Park Trees</div></div>
        <div class="stat"><div class="val">${data.category_counts.roadside}</div><div class="lbl">Roadside Trees</div></div>
        <div class="stat"><div class="val">${data.category_counts.residential}</div><div class="lbl">Residential Trees</div></div>
      `;
      document.getElementById('panel').src = 'data:image/png;base64,' + data.diagnostic_panel_base64;
      const preview = { ...data, overlay_base64: '[omitted]', diagnostic_panel_base64: '[omitted]', trees: data.trees.slice(0, 30) };
      document.getElementById('json').textContent = JSON.stringify(preview, null, 2);
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML)


@app.get("/health")
def health() -> dict:
    pipe = get_pipeline()
    return {
        "status": "ok",
        "device": str(pipe.device),
        "stage1_unet_loaded": pipe.stage1_loaded,
        "stage2_cgan_loaded": pipe.stage2_loaded,
        "tile_size": pipe.cfg.tile_size,
    }


@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(default=None, ge=0.05, le=0.95),
    min_distance: Optional[int] = Query(default=None, ge=3, le=50),
    mpp: Optional[float] = Query(default=None, gt=0.0, le=50.0),
    include_overlay: bool = Query(default=True),
    include_panel: bool = Query(default=False),
) -> dict:
    image = _read_upload_image(file)
    pipe = get_pipeline()
    res = pipe.predict(image, threshold=threshold, min_distance=min_distance, mpp=mpp)

    payload = {
        "tile_size": res["tile_size"],
        "original_size": res["original_size"],
        "mpp": res["mpp"],
        "tree_count": res["tree_count"],
        "canopy_cover_pct": res["canopy_cover_pct"],
        "trees_per_acre": res["trees_per_acre"],
        "category_counts": res["category_counts"],
        "trees": res["trees"],
    }
    if include_overlay:
        payload["overlay_base64"] = pil_to_base64_png(pipe.render_overlay(res))
    if include_panel:
        payload["diagnostic_panel_base64"] = pil_to_base64_png(pipe.render_diagnostic_panel(res))
    return payload


@app.post("/predict/overlay")
def predict_overlay(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(default=None, ge=0.05, le=0.95),
    min_distance: Optional[int] = Query(default=None, ge=3, le=50),
    panel: bool = Query(default=False, description="Return 4-panel diagnostic strip if true"),
) -> Response:
    image = _read_upload_image(file)
    pipe = get_pipeline()
    res = pipe.predict(image, threshold=threshold, min_distance=min_distance)
    out_img = pipe.render_diagnostic_panel(res) if panel else pipe.render_overlay(res)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/compare")
def compare_before_after(
    before_file: UploadFile = File(...),
    after_file: UploadFile = File(...),
    threshold: Optional[float] = Query(default=None, ge=0.05, le=0.95),
    min_distance: Optional[int] = Query(default=None, ge=3, le=50),
    mpp: Optional[float] = Query(default=None, gt=0.0, le=50.0),
) -> dict:
    before_img = _read_upload_image(before_file)
    after_img = _read_upload_image(after_file)
    pipe = get_pipeline()
    diff = pipe.compare_before_after(before_img, after_img, threshold=threshold, min_distance=min_distance, mpp=mpp)
    overlay = diff.pop("comparison_overlay")
    diff["comparison_overlay_base64"] = pil_to_base64_png(overlay)
    return diff


@app.get("/samples/{sample_name}")
def get_sample_tile(sample_name: str) -> Response:
    safe_name = sample_name.replace("\\", "/").split("/")[-1]
    path = SAMPLE_TILES_DIR / safe_name
    if not path.exists() or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        raise HTTPException(status_code=404, detail="Sample tile not found.")
    return Response(content=path.read_bytes(), media_type="image/jpeg")


@app.get("/dataset/stats")
def dataset_stats() -> dict:
    canopy_pairs = discover_canopy_samples(CANOPY_DATA_DIR) if CANOPY_DATA_DIR.exists() else []
    ut3d = load_urbantree3d_summary(URBANTREE3D_DIR / "tree_metadata_training_model.csv")
    return {
        "tree_canopies_tiles": len(canopy_pairs),
        "urbantree3d": ut3d,
    }
