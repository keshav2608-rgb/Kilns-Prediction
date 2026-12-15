"""Export deduplicated georeferenced OBB detections as GeoJSON or OGC GeoPackage (.gpkg)."""

import json
from pathlib import Path
import sqlite3
import struct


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
                    **det.metadata,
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


def _to_gpkg_geometry(geometry_dict, srs_id=4326):
    """Wrap standard Shapely WKB in an OGC GeoPackage 8-byte binary header (little-endian, no envelope)."""
    from shapely.geometry import shape

    wkb = shape(geometry_dict).wkb
    # Header: magic='GP', version=0, flags=0x01 (little endian, no envelope), srs_id=int32
    return struct.pack("<2sBBi", b"GP", 0, 1, srs_id) + wkb


def write_geopackage(geojson_obj, output_path, layer_name="kiln_detections"):
    """Export an EPSG:4326 GeoJSON FeatureCollection as a standards-compliant OGC GeoPackage."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    from shapely.geometry import shape

    features = geojson_obj.get("features", [])
    bounds_list = [shape(feat["geometry"]).bounds for feat in features if feat.get("geometry")]
    if bounds_list:
        min_x = min(b[0] for b in bounds_list)
        min_y = min(b[1] for b in bounds_list)
        max_x = max(b[2] for b in bounds_list)
        max_y = max(b[3] for b in bounds_list)
    else:
        min_x = min_y = max_x = max_y = 0.0

    safe_table = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in layer_name) or "kiln_detections"
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("PRAGMA application_id = 1196444487;")  # 'GPKG'
        conn.execute("PRAGMA user_version = 10300;")
        conn.executescript(
            """
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL, description TEXT
            );
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
                identifier TEXT UNIQUE, description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER
            );
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL, column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL,
                z TINYINT NOT NULL, m TINYINT NOT NULL,
                CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name)
            );
            """
        )
        conn.executemany(
            "INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)",
            [
                ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", "undefined"),
                ("Undefined geographic SRS", 0, "NONE", 0, "undefined", "undefined"),
                (
                    "WGS 84 geodetic",
                    4326,
                    "EPSG",
                    4326,
                    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]',
                    "WGS 84 (EPSG:4326)",
                ),
            ],
        )
        conn.execute(
            f"""
            CREATE TABLE "{safe_table}" (
                fid INTEGER PRIMARY KEY AUTOINCREMENT,
                geom BLOB,
                kiln_id TEXT,
                class_name TEXT,
                confidence REAL,
                district TEXT,
                compliance_status TEXT,
                assessment_state TEXT,
                properties_json TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, min_y, max_x, max_y, srs_id) VALUES (?,?,?,?,?,?,?,?,?)",
            (safe_table, "features", safe_table, "GeoAI kiln candidates", min_x, min_y, max_x, max_y, 4326),
        )
        conn.execute(
            "INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,?,?)",
            (safe_table, "geom", "POLYGON", 4326, 0, 0),
        )
        for feat in features:
            props = feat.get("properties", {})
            conn.execute(
                f'INSERT INTO "{safe_table}" (geom, kiln_id, class_name, confidence, district, compliance_status, assessment_state, properties_json) VALUES (?,?,?,?,?,?,?,?)',
                (
                    _to_gpkg_geometry(feat["geometry"], srs_id=4326),
                    props.get("kiln_id") or str(feat.get("id") or ""),
                    props.get("class_name"),
                    float(props["confidence"]) if props.get("confidence") is not None else None,
                    props.get("district"),
                    props.get("compliance_status"),
                    props.get("assessment_state"),
                    json.dumps(props),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return path
