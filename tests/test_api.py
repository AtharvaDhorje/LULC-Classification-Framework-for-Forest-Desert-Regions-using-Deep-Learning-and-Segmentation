"""Integration tests for the FastAPI Urban Tree Localization endpoints."""

import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _make_sample_png_bytes(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 180, size=(256, 256, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_ui():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["tile_size"] == 256

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Where Are the City Trees?" in ui.text


def test_predict_json_and_overlay():
    png = _make_sample_png_bytes(1)
    r = client.post("/predict", files={"file": ("tile.png", png, "image/png")})
    assert r.status_code == 200
    data = r.json()
    assert "tree_count" in data
    assert "trees" in data
    assert "category_counts" in data
    assert "overlay_base64" in data

    r_img = client.post("/predict/overlay?panel=true", files={"file": ("tile.png", png, "image/png")})
    assert r_img.status_code == 200
    assert r_img.headers["content-type"] == "image/png"
    im = Image.open(io.BytesIO(r_img.content))
    assert im.size == (256 * 4, 256)


def test_compare_before_after():
    b_png = _make_sample_png_bytes(2)
    a_png = _make_sample_png_bytes(3)
    r = client.post(
        "/compare",
        files={
            "before_file": ("before.png", b_png, "image/png"),
            "after_file": ("after.png", a_png, "image/png"),
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "net_tree_change" in body
    assert "comparison_overlay_base64" in body


def test_dataset_stats():
    r = client.get("/dataset/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["tree_canopies_tiles"] > 0
    assert body["urbantree3d"]["available"] is True
    assert body["urbantree3d"]["total_trees"] == 152
