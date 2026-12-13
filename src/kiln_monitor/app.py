"""FastAPI web application and backend service helpers for Brick Kiln Compliance Monitor."""

import json
from pathlib import Path
import tempfile

from .geo_export import detections_to_geojson
from .inference import (
    UltralyticsObbPredictor,
    load_geotiff_with_rasterio,
    run_tiled_inference,
)
from .receptors import load_receptors_geojson
from .rules import REQUIRED_FLAG_PHRASE, load_rules
from .screening import DEFAULT_BOUNDARY_PATH, screen_detections

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_WEIGHTS_SHA256 = "4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81"
DEFAULT_WEIGHTS_PATH = ROOT / "artifacts" / "models" / "baseline_256_seed42_best.pt"


def load_benchmark_summary(root=ROOT):
    """Load verified Phase 3-5 metrics from artifacts without exposing sealed test data."""
    phase5_path = root / "artifacts" / "phase5" / "geo_eval_report.json"
    if phase5_path.is_file():
        return json.loads(phase5_path.read_text(encoding="utf-8"))
    val_path = root / "artifacts" / "baseline_review" / "validation_metrics_from_notebook.json"
    reg_path = root / "artifacts" / "baseline_review" / "regional_validation_metrics_from_notebook.json"
    return {
        "selected_model": "baseline_256_seed42",
        "baseline_generalisation": {
            "pooled_val": json.loads(val_path.read_text(encoding="utf-8")) if val_path.is_file() else None,
            "regional_val": json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.is_file() else None,
        },
        "test_isolation": {"final_test_state": "IN-BR", "test_evaluated_in_phase5": False},
    }


def build_illustrative_screening_fixture():
    """Return a clearly labelled synthetic GeoJSON fixture to exercise screening layers."""
    detections = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "fixture-01",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[77.1450, 28.8150], [77.1460, 28.8150], [77.1460, 28.8160], [77.1450, 28.8160], [77.1450, 28.8150]]],
                },
                "properties": {
                    "kiln_id": "fixture-01",
                    "class_name": "FCBK",
                    "confidence": 0.74,
                    "georeference_source": "Illustrative synthetic fixture (not an observed kiln)",
                },
            },
            {
                "type": "Feature",
                "id": "fixture-02",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[77.0400, 28.9500], [77.0410, 28.9500], [77.0410, 28.9510], [77.0400, 28.9510], [77.0400, 28.9500]]],
                },
                "properties": {
                    "kiln_id": "fixture-02",
                    "class_name": "Zigzag",
                    "confidence": 0.86,
                    "georeference_source": "Illustrative synthetic fixture (not an observed kiln)",
                },
            },
            {
                "type": "Feature",
                "id": "fixture-03",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[77.0450, 28.9505], [77.0460, 28.9505], [77.0460, 28.9515], [77.0450, 28.9515], [77.0450, 28.9505]]],
                },
                "properties": {
                    "kiln_id": "fixture-03",
                    "class_name": "Zigzag",
                    "confidence": 0.81,
                    "georeference_source": "Illustrative synthetic fixture (not an observed kiln)",
                },
            },
        ],
    }
    receptors = {
        "type": "FeatureCollection",
        "metadata": {"attribution": "© OpenStreetMap contributors (ODbL) — synthetic fixture proxy"},
        "features": [
            {
                "type": "Feature",
                "id": "fixture-rec-1",
                "geometry": {"type": "Point", "coordinates": [77.0412, 28.9542]},
                "properties": {
                    "category": "habitation_proxy",
                    "name": "Synthetic Village Proxy",
                },
            }
        ],
    }
    screened = screen_detections(detections, receptors_geojson=receptors)
    screened["metadata"]["is_synthetic_fixture"] = True
    screened["metadata"]["fixture_notice"] = (
        "Illustrative synthetic screening fixture only. Upload a GeoTIFF (.tif) or "
        "GeoJSON via POST /api/screen for real satellite detections."
    )
    return {
        "mode": "synthetic_fixture",
        "screened": screened,
        "receptors": receptors,
    }


def load_active_map_payload(root=ROOT):
    """Return live screened Sentinel-2 detections if generated, else the labelled synthetic fixture."""
    live_screened = root / "artifacts" / "live_demo" / "screened_detections.geojson"
    live_receptors = root / "artifacts" / "live_demo" / "delhi_ncr_receptors.geojson"
    if live_screened.is_file():
        screened = json.loads(live_screened.read_text(encoding="utf-8"))
        screened.setdefault("metadata", {})["is_synthetic_fixture"] = False
        receptors = load_receptors_geojson(live_receptors) if live_receptors.is_file() else None
        return {
            "mode": "live_geotiff",
            "screened": screened,
            "receptors": receptors,
        }
    return build_illustrative_screening_fixture()


def run_screening_payload(payload):
    """Validate and screen a JSON payload containing detections and optional receptors."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object")
    detections = payload.get("detections", payload)
    if detections.get("type") != "FeatureCollection":
        raise ValueError("detections must be a GeoJSON FeatureCollection")
    receptors = payload.get("receptors")
    if receptors is not None and receptors.get("type") != "FeatureCollection":
        raise ValueError("receptors must be a GeoJSON FeatureCollection when supplied")
    return screen_detections(detections, receptors_geojson=receptors)


def infer_and_screen_geotiff_bytes(
    geotiff_bytes,
    filename="uploaded.tif",
    weights_path=DEFAULT_WEIGHTS_PATH,
    receptors_geojson=None,
    conf=0.25,
):
    """Run real YOLO11n-OBB tiled inference + siting screening on uploaded GeoTIFF bytes."""
    if not geotiff_bytes:
        raise ValueError("Uploaded GeoTIFF file is empty")
    if not Path(weights_path).is_file():
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    predictor = UltralyticsObbPredictor(
        weights_path=weights_path,
        expected_sha256=DEFAULT_WEIGHTS_SHA256,
        imgsz=256,
        conf=conf,
        iou=0.7,
        device="cpu",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tif_path = Path(tmp) / Path(filename).name
        tif_path.write_bytes(geotiff_bytes)
        image_rgb, affine = load_geotiff_with_rasterio(tif_path)

    inf = run_tiled_inference(
        image_rgb=image_rgb,
        affine=affine,
        predictor=predictor,
        tile_size=128,
        stride=96,
        dedup_iou=0.5,
    )
    geojson = detections_to_geojson(
        inf["deduplicated_detections"],
        model_id="baseline_256_seed42",
        source_note=f"Live GeoTIFF affine ({Path(filename).name})",
    )
    screened = screen_detections(geojson, receptors_geojson=receptors_geojson)
    screened["metadata"]["is_synthetic_fixture"] = False
    screened["metadata"]["inference_windows"] = inf["windows"]
    screened["metadata"]["raw_detections"] = inf["raw_detections"]
    return screened


def create_app(root=ROOT):
    """Build the FastAPI application; raises clear error if fastapi is not installed."""
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise RuntimeError(
            "fastapi is not installed in this environment. "
            "Install requirements-app.in in PowerShell to run the web server."
        ) from exc

    app = FastAPI(
        title="Brick Kiln Compliance Monitor",
        description=(
            "GeoAI siting screening for Delhi NCT (MoEFCC G.S.R. 143(E) & DPCC notice). "
            f"All flagged items state: {REQUIRED_FLAG_PHRASE}."
        ),
        version="0.9.1",
    )
    val_preview_dir = root / "artifacts" / "real_val_preview"
    weights_path = root / "artifacts" / "models" / "baseline_256_seed42_best.pt"

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "required_flag_phrase": REQUIRED_FLAG_PHRASE,
            "weights_ready": weights_path.is_file(),
            "live_demo_ready": (root / "artifacts" / "live_demo" / "screened_detections.geojson").is_file(),
        }

    @app.get("/api/rules")
    def rules():
        return load_rules()

    @app.get("/api/boundary")
    def boundary():
        if not DEFAULT_BOUNDARY_PATH.is_file():
            raise HTTPException(status_code=404, detail="Delhi NCT research boundary not found")
        return json.loads(DEFAULT_BOUNDARY_PATH.read_text(encoding="utf-8"))

    @app.get("/api/metrics")
    def metrics():
        return load_benchmark_summary(root=root)

    @app.get("/api/fixture")
    def fixture():
        return load_active_map_payload(root=root)

    @app.get("/api/val-preview")
    def val_preview():
        manifest = val_preview_dir / "manifest.json"
        if not manifest.is_file():
            return {"samples": [], "source": "No validation preview generated yet"}
        return json.loads(manifest.read_text(encoding="utf-8"))

    @app.get("/api/val-preview/image/{filename}")
    def val_preview_image(filename: str):
        safe_name = Path(filename).name
        target = val_preview_dir / safe_name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Preview image not found")
        return FileResponse(target)

    @app.post("/api/screen")
    def screen(payload: dict):
        try:
            screened = run_screening_payload(payload)
            screened["metadata"]["is_synthetic_fixture"] = False
            return screened
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/infer-geotiff")
    async def infer_geotiff(request: Request, filename: str = "uploaded.tif", conf: float = 0.25):
        body = await request.body()
        receptors = None
        live_rec = root / "artifacts" / "live_demo" / "delhi_ncr_receptors.geojson"
        if live_rec.is_file():
            receptors = load_receptors_geojson(live_rec)
        try:
            return infer_and_screen_geotiff_bytes(
                body,
                filename=filename,
                weights_path=weights_path,
                receptors_geojson=receptors,
                conf=conf,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app
