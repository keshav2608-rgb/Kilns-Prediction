"""Export deduplicated georeferenced OBB detections as RFC 7946 GeoJSON (EPSG:4326)."""

import json
from pathlib import Path


def _build_to_wgs84_transformer(source_crs):
    upper = source_crs.strip().upper()
    if upper in ("EPSG:4326", "OGC:CRS84", "CRS84"):
        return None
    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise RuntimeError(
            f"pyproj is required to reproject {source_crs} to EPSG:4326. "
            "Install requirements-app.in in PowerShell."
        ) from exc
    return Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)


def detections_to_geojson(detections, model_id="baseline_256_seed42", source_note="GeoTIFF affine"):
    """Convert Detection objects into an EPSG:4326 GeoJSON FeatureCollection."""
    transformers = {}
    features = []

    for idx, det in enumerate(detections, start=1):
        if det.crs not in transformers:
            transformers[det.crs] = _build_to_wgs84_transformer(det.crs)
        transformer = transformers[det.crs]

        lonlat_ring = []
        for x, y in det.world_corners:
            if transformer is None:
                lon, lat = float(x), float(y)
            else:
                lon, lat = transformer.transform(float(x), float(y))
            lonlat_ring.append([round(lon, 7), round(lat, 7)])
        lonlat_ring.append(lonlat_ring[0])

        cx = sum(pt[0] for pt in lonlat_ring[:-1]) / len(det.world_corners)
        cy = sum(pt[1] for pt in lonlat_ring[:-1]) / len(det.world_corners)

        features.append(
            {
                "type": "Feature",
                "id": f"kiln-{idx:04d}",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [lonlat_ring],
                },
                "properties": {
                    "kiln_id": f"kiln-{idx:04d}",
                    "class_id": det.class_id,
                    "class_name": det.class_name,
                    "confidence": round(det.confidence, 4),
                    "centroid_lon": round(cx, 7),
                    "centroid_lat": round(cy, 7),
                    "source_crs": det.crs,
                    "model_id": model_id,
                    "georeference_source": source_note,
                    "verification_status": "candidate detection; requires screening and field verification",
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "name": "kiln_detections",
        "metadata": {
            "crs": "EPSG:4326",
            "model_id": model_id,
            "feature_count": len(features),
            "disclaimer": (
                "Candidate satellite detections only; do not establish fuel, permits, "
                "operating status, or legal compliance."
            ),
        },
        "features": features,
    }


def write_geojson(geojson_obj, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(geojson_obj, indent=2), encoding="utf-8")
    return path
