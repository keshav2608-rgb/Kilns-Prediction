"""FastAPI web application and backend service helpers for Brick Kiln Compliance Monitor."""

import csv
import io
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Literal

from .geo_export import detections_to_geojson, write_geopackage
from .inference import (
    UltralyticsObbPredictor,
    load_geotiff_with_rasterio,
    run_tiled_inference,
)
from .receptors import load_receptors_geojson
from .rules import REQUIRED_FLAG_PHRASE, load_rules
from .screening import DEFAULT_BOUNDARY_PATH, _make_metric_distance_fn, screen_detections

logger = logging.getLogger("kiln_monitor.api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('{"logger":"%(name)s","level":"%(levelname)s","msg":"%(message)s"}'))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_WEIGHTS_SHA256 = "4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81"
DEFAULT_WEIGHTS_PATH = ROOT / "artifacts" / "models" / "baseline_256_seed42_best.pt"


def load_benchmark_summary(root=ROOT):
    """Load verified Phase 3-5 metrics from artifacts without exposing sealed test data."""
    phase5_path = root / "artifacts" / "phase5" / "geo_eval_report.json"
    if phase5_path.is_file():
        summary = json.loads(phase5_path.read_text(encoding="utf-8"))
        final_path = root / 'artifacts' / 'final_test' / 'bihar_test_metrics.json'
        summary['final_test_evaluated'] = final_path.is_file()
        summary['final_test'] = json.loads(final_path.read_text(encoding='utf-8')) if final_path.is_file() else None
        return summary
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
        old_metadata = screened.get('metadata', {})
        screened = screen_detections(screened, receptors_geojson=receptors)
        screened['metadata'].update({k: v for k, v in old_metadata.items()
                                    if k in ('scene_id', 'scene_datetime', 'is_synthetic_fixture')})
        screened['metadata']['validation_notice'] = (
            'Cached exploratory scene candidates. Original crop lacks recorded local cloud QA; '
            'receptor download returned zero features and is unverified. '
            'Outside Delhi, state-specific rules are not assessed. This is not validated field evidence.'
        )
        return {
            "mode": "cached_scene_candidates",
            "screened": screened,
            "receptors": receptors,
        }
    return build_illustrative_screening_fixture()


def run_screening_payload(payload, rules_config=None):
    """Validate and screen a JSON payload containing detections and optional receptors."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object")
    detections = payload.get("detections", payload)
    if not isinstance(detections, dict) or detections.get("type") != "FeatureCollection":
        raise ValueError("detections must be a GeoJSON FeatureCollection")
    receptors = payload.get("receptors")
    if receptors is not None and (not isinstance(receptors, dict) or receptors.get("type") != "FeatureCollection"):
        raise ValueError("receptors must be a GeoJSON FeatureCollection when supplied")
    if not isinstance(detections.get('features'), list) or len(detections['features']) > 2000:
        raise ValueError('Pilot screening requires at most 2,000 features')
    from .districts import assign_districts
    detections = assign_districts(detections, os.environ.get('DISTRICT_BOUNDARIES'))
    database_url = os.environ.get('DATABASE_URL')
    if database_url:
        from .database import screen_and_store
        return screen_and_store(database_url, detections, receptors, rules_config=rules_config)
    return screen_detections(detections, receptors_geojson=receptors, rules_config=rules_config)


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
        import rasterio.errors
        try:
            image_rgb, affine = load_geotiff_with_rasterio(tif_path)
        except rasterio.errors.RasterioError as exc:
            raise ValueError('Uploaded file is not a readable supported GeoTIFF') from exc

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
    screened = run_screening_payload({'detections': geojson, 'receptors': receptors_geojson})
    screened["metadata"]["is_synthetic_fixture"] = False
    screened["metadata"]["inference_windows"] = inf["windows"]
    screened["metadata"]["raw_detections"] = inf["raw_detections"]
    screened['metadata']['skipped_windows_cloud_or_nodata'] = inf['skipped_windows_cloud_or_nodata']
    return screened


def _load_local_verifications(root=ROOT):
    path = root / "artifacts" / "live_demo" / "verifications.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_local_verification(root, kiln_id, decision, reviewer, notes):
    path = root / "artifacts" / "live_demo" / "verifications.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    current = _load_local_verifications(root)
    record = {
        "kiln_id": str(kiln_id),
        "decision": decision,
        "reviewer": str(reviewer),
        "notes": str(notes),
    }
    current[str(kiln_id)] = record
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return record


def _apply_verifications(result, root=ROOT):
    reviews = _load_local_verifications(root)
    if os.environ.get("DATABASE_URL"):
        try:
            from .database import list_verifications
            for row in reversed(list_verifications(os.environ["DATABASE_URL"])):
                reviews[row["kiln_id"]] = row
        except RuntimeError:
            pass
    if not reviews:
        return result
    for feat in result.get("features", []):
        props = feat.get("properties", {})
        kid = str(props.get("kiln_id") or feat.get("id") or "")
        if kid in reviews:
            dec = reviews[kid]["decision"]
            props["human_review"] = dec
            props["human_reviewer"] = reviews[kid].get("reviewer", "analyst")
            props["human_notes"] = reviews[kid].get("notes", "")
            if dec in ("Human verified", "Human rejected"):
                props["assessment_state"] = dec
    return result


def create_app(root=ROOT):
    """Build the FastAPI application; raises clear error if fastapi is not installed."""
    try:
        from fastapi import FastAPI, HTTPException, Request, Query
        from fastapi.responses import FileResponse, Response
        from pydantic import BaseModel, Field
        from starlette.concurrency import run_in_threadpool
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise RuntimeError(
            "fastapi is not installed in this environment. "
            "Install requirements-app.in in PowerShell to run the web server."
        ) from exc

    class VerificationRequest(BaseModel):
        decision: Literal["Human verified", "Human rejected", "Pending review"]
        reviewer: str = Field(default="analyst", min_length=1, max_length=120)
        notes: str = Field(default="", max_length=1000)

    class RuleUpdateRequest(BaseModel):
        rule_id: str = Field(min_length=1, max_length=120)
        threshold_m: float = Field(gt=0, le=50000)

    app = FastAPI(
        title="Brick Kiln Compliance Monitor",
        description=(
            "GeoAI siting screening for Delhi NCT (MoEFCC G.S.R. 143(E) & DPCC notice). "
            f"All flagged items state: {REQUIRED_FLAG_PHRASE}."
        ),
        version="0.9.2",
    )
    val_preview_dir = root / "artifacts" / "real_val_preview"
    weights_path = root / "artifacts" / "models" / "baseline_256_seed42_best.pt"
    rules_override_path = root / "artifacts" / "live_demo" / "rules_override.json"

    def active_rules():
        if rules_override_path.is_file():
            return load_rules(rules_override_path)
        return load_rules()

    @app.exception_handler(RuntimeError)
    async def backend_unavailable(request, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=503, content={'detail': str(exc)})

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "required_flag_phrase": REQUIRED_FLAG_PHRASE,
            "weights_ready": weights_path.is_file(),
            "live_demo_ready": (root / "artifacts" / "live_demo" / "screened_detections.geojson").is_file(),
            "screening_backend": "postgis" if os.environ.get('DATABASE_URL') else "shapely",
        }

    @app.get("/api/rules")
    def rules():
        return active_rules()

    @app.put("/api/rules")
    def update_rule(body: RuleUpdateRequest):
        cfg = json.loads(json.dumps(active_rules()))
        updated = False
        for rule in cfg["rules"]:
            if rule["rule_id"] == body.rule_id:
                if rule["type"] not in ("min_distance_to_receptor", "min_inter_kiln_distance"):
                    raise HTTPException(400, f"Rule '{body.rule_id}' does not use threshold_m")
                rule["threshold_m"] = float(body.threshold_m)
                updated = True
                break
        if not updated:
            raise HTTPException(404, f"Rule '{body.rule_id}' not found")
        rules_override_path.parent.mkdir(parents=True, exist_ok=True)
        rules_override_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        validated = load_rules(rules_override_path)
        logger.info("Updated rule %s threshold_m=%s", body.rule_id, body.threshold_m)
        return validated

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

    def active_result():
        if os.environ.get('DATABASE_URL'):
            from .database import latest_result
            result = latest_result(os.environ['DATABASE_URL'])
            if result is not None:
                return _apply_verifications(result, root=root)
        return _apply_verifications(load_active_map_payload(root=root)['screened'], root=root)

    def _find_kiln_or_404(kiln_id):
        result = active_result()
        for feat in result.get('features', []):
            fid = feat.get('properties', {}).get('kiln_id') or feat.get('id')
            if str(fid) == str(kiln_id):
                return feat, result
        raise HTTPException(status_code=404, detail=f"Kiln '{kiln_id}' not found")

    @app.get('/api/kilns')
    def kilns(district: str | None = None, kiln_type: str | None = None,
              flagged: bool | None = None, min_confidence: float = Query(0, ge=0, le=1)):
        result = active_result()
        features = []
        for feature in result['features']:
            p = feature['properties']
            if district is not None and p.get('district', 'Unknown — district boundaries not supplied') != district:
                continue
            if kiln_type is not None and p.get('class_name') != kiln_type:
                continue
            if flagged is not None and (p.get('compliance_status') == REQUIRED_FLAG_PHRASE) != flagged:
                continue
            if p.get('confidence', 0) >= min_confidence:
                features.append(feature)
        return {**result, 'features': features, 'matched_count': len(features)}

    @app.get('/api/kilns/{kiln_id}')
    def get_kiln(kiln_id: str):
        feat, _ = _find_kiln_or_404(kiln_id)
        return feat

    @app.get('/api/kilns/{kiln_id}/receptors')
    def get_kiln_receptors(kiln_id: str, radius_m: float = Query(5000.0, gt=0, le=50000)):
        feat, _ = _find_kiln_or_404(kiln_id)
        receptors = load_active_map_payload(root=root).get('receptors') or {"features": []}
        cfg = active_rules()
        dist_fn, method = _make_metric_distance_fn(cfg.get('metric_crs', 'EPSG:32643'))
        nearby = []
        for rec in receptors.get('features', []):
            d_m = dist_fn(feat['geometry'], rec['geometry'])
            if d_m <= radius_m:
                rp = rec.get('properties', {})
                nearby.append({
                    'receptor_id': rec.get('id'),
                    'category': rp.get('category'),
                    'amenity': rp.get('amenity'),
                    'name': rp.get('name') or '',
                    'distance_m': round(d_m, 2),
                    'geometry': rec.get('geometry'),
                })
        nearby.sort(key=lambda item: item['distance_m'])
        return {'kiln_id': kiln_id, 'radius_m': radius_m, 'measurement_method': method, 'count': len(nearby), 'receptors': nearby}

    @app.patch('/api/kilns/{kiln_id}/verify')
    def verify_kiln(kiln_id: str, body: VerificationRequest):
        feat, result = _find_kiln_or_404(kiln_id)
        if os.environ.get('DATABASE_URL'):
            from .database import record_verification
            saved = record_verification(
                os.environ['DATABASE_URL'],
                kiln_id=kiln_id,
                decision=body.decision,
                reviewer=body.reviewer,
                notes=body.notes,
                run_id=result.get('metadata', {}).get('run_id'),
            )
        else:
            saved = _save_local_verification(root, kiln_id, body.decision, body.reviewer, body.notes)
        logger.info("Human review recorded kiln=%s decision=%s", kiln_id, body.decision)
        updated_feat, _ = _find_kiln_or_404(kiln_id)
        return {'verification': saved, 'feature': updated_feat}

    @app.get('/api/report')
    def compliance_report():
        result = active_result()
        feats = result.get('features', [])
        by_class = {}
        by_state = {}
        for f in feats:
            p = f.get('properties', {})
            cls_name = p.get('class_name') or 'Unknown'
            st_name = p.get('assessment_state') or 'Unknown'
            by_class[cls_name] = by_class.get(cls_name, 0) + 1
            by_state[st_name] = by_state.get(st_name, 0) + 1
        sweep_path = root / 'artifacts' / 'phase5' / 'threshold_sweep_dev.json'
        exp_a_path = root / 'artifacts' / 'experiments' / 'experiment_a_uncertainty.json'
        return {
            'total_detections': len(feats),
            'by_class': by_class,
            'by_assessment_state': by_state,
            'rules_jurisdiction': active_rules().get('jurisdiction'),
            'mandatory_disclaimers': active_rules().get('mandatory_disclaimers'),
            'benchmark_summary': load_benchmark_summary(root=root),
            'threshold_sweep': json.loads(sweep_path.read_text(encoding='utf-8')) if sweep_path.is_file() else None,
            'experiment_a_sensitivity': json.loads(exp_a_path.read_text(encoding='utf-8')) if exp_a_path.is_file() else None,
        }

    @app.get('/api/districts')
    def districts():
        return sorted({f['properties'].get('district', 'Unknown — district boundaries not supplied')
                       for f in active_result()['features']})

    @app.get('/api/alerts')
    def alerts():
        return kilns(flagged=True, min_confidence=0)

    @app.get('/api/export')
    def export(format: str = 'geojson', district: str | None = None,
               kiln_type: str | None = None, flagged: bool | None = None):
        result = kilns(district, kiln_type, flagged, min_confidence=0)
        if format == 'geojson':
            return Response(json.dumps(result), media_type='application/geo+json',
                            headers={'Content-Disposition': 'attachment; filename=kilns.geojson'})
        if format == 'gpkg':
            with tempfile.TemporaryDirectory() as tmp:
                gpkg_path = Path(tmp) / 'kilns.gpkg'
                write_geopackage(result, gpkg_path)
                return Response(gpkg_path.read_bytes(), media_type='application/geopackage+sqlite3',
                                headers={'Content-Disposition': 'attachment; filename=kilns.gpkg'})
        if format != 'csv':
            raise HTTPException(400, 'format must be geojson, gpkg, or csv')
        output = io.StringIO()
        fields = ['kiln_id', 'class_name', 'confidence', 'district', 'compliance_status', 'measurement_method']
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for f in result['features']:
            # Prevent spreadsheet formula execution for externally supplied labels.
            writer.writerow({k: ("'" + str(v) if str(v).startswith(('=', '+', '-', '@')) else v)
                             for k, v in f['properties'].items() if k in fields})
        return Response(output.getvalue(), media_type='text/csv',
                        headers={'Content-Disposition': 'attachment; filename=kilns.csv'})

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
            screened = run_screening_payload(payload, rules_config=active_rules())
            screened["metadata"]["is_synthetic_fixture"] = False
            return screened
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/infer-geotiff")
    async def infer_geotiff(request: Request, filename: str = "uploaded.tif", conf: float = Query(0.25, ge=0.01, le=1)):
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 64 * 1024 * 1024:
                raise HTTPException(413, 'Pilot upload limit is 64 MiB')
        receptors = None
        live_rec = root / "artifacts" / "live_demo" / "delhi_ncr_receptors.geojson"
        if live_rec.is_file():
            receptors = load_receptors_geojson(live_rec)
        try:
            return await run_in_threadpool(infer_and_screen_geotiff_bytes,
                bytes(body),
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
