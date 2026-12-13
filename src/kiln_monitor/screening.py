"""Spatial compliance screening using metric CRS (UTM 43N / Shapely) or spherical fallback."""

import json
import math
from pathlib import Path

from .audit import haversine
from .rules import REQUIRED_FLAG_PHRASE, load_rules
from .spatial_split import StateBoundaries

DEFAULT_BOUNDARY_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "delhi_nct_boundary_research.geojson"
)


def _has_shapely_pyproj():
    try:
        import pyproj  # noqa: F401
        import shapely  # noqa: F401
        return True
    except ImportError:
        return False


def _geometry_centroid_lonlat(geometry):
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Point":
        return float(coords[0]), float(coords[1])
    if gtype == "Polygon":
        ring = coords[0][:-1] if len(coords[0]) > 1 and coords[0][0] == coords[0][-1] else coords[0]
        return (
            sum(p[0] for p in ring) / len(ring),
            sum(p[1] for p in ring) / len(ring),
        )
    if gtype == "MultiPolygon":
        pts = [p for poly in coords for p in poly[0]]
        return (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
        )
    raise ValueError(f"Unsupported geometry type: {gtype}")


def _extract_vertices(geometry):
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Point":
        return [(float(coords[0]), float(coords[1]))]
    if gtype == "Polygon":
        return [(float(p[0]), float(p[1])) for p in coords[0]]
    if gtype == "MultiPolygon":
        return [(float(p[0]), float(p[1])) for poly in coords for p in poly[0]]
    raise ValueError(f"Unsupported geometry type: {gtype}")


def _local_point_to_segment_m(lon_p, lat_p, lon_a, lat_a, lon_b, lat_b):
    """Distance in metres from point P to segment AB using local spherical scaling."""
    lat_rad = math.radians((lat_p + lat_a + lat_b) / 3.0)
    m_per_deg_lat = 111132.92
    m_per_deg_lon = 111319.49 * math.cos(lat_rad)
    px, py = (lon_p - lon_a) * m_per_deg_lon, (lat_p - lat_a) * m_per_deg_lat
    bx, by = (lon_b - lon_a) * m_per_deg_lon, (lat_b - lat_a) * m_per_deg_lat
    seg_len2 = bx * bx + by * by
    if seg_len2 <= 1e-12:
        return haversine(lat_p, lon_p, lat_a, lon_a)
    t = max(0.0, min(1.0, (px * bx + py * by) / seg_len2))
    proj_lon = lon_a + t * (lon_b - lon_a)
    proj_lat = lat_a + t * (lat_b - lat_a)
    return haversine(lat_p, lon_p, proj_lat, proj_lon)


def _spherical_min_distance_m(geom_a, geom_b):
    verts_a = _extract_vertices(geom_a)
    verts_b = _extract_vertices(geom_b)
    best = None
    for lon_a, lat_a in verts_a:
        if len(verts_b) == 1:
            d = haversine(lat_a, lon_a, verts_b[0][1], verts_b[0][0])
            best = d if best is None or d < best else best
        else:
            for (b1x, b1y), (b2x, b2y) in zip(verts_b, verts_b[1:]):
                d = _local_point_to_segment_m(lon_a, lat_a, b1x, b1y, b2x, b2y)
                best = d if best is None or d < best else best
    for lon_b, lat_b in verts_b:
        if len(verts_a) > 1:
            for (a1x, a1y), (a2x, a2y) in zip(verts_a, verts_a[1:]):
                d = _local_point_to_segment_m(lon_b, lat_b, a1x, a1y, a2x, a2y)
                best = d if best is None or d < best else best
    return round(best if best is not None else 0.0, 2)


def _make_metric_distance_fn(metric_crs):
    """Return (distance_m(geom_a, geom_b), method_label)."""
    if _has_shapely_pyproj():
        from pyproj import Transformer
        from shapely.geometry import shape
        from shapely.ops import transform

        transformer = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)

        def metric_distance(geom_a, geom_b):
            sa = transform(transformer.transform, shape(geom_a))
            sb = transform(transformer.transform, shape(geom_b))
            return round(float(sa.distance(sb)), 2)

        return metric_distance, f"metric_crs_{metric_crs.lower().replace(':', '_')}_shapely"

    return _spherical_min_distance_m, "spherical_haversine_point_to_segment_fallback"


def screen_detections(
    detections_geojson,
    receptors_geojson=None,
    rules_config=None,
    boundary_geojson=None,
):
    """Evaluate candidate kiln detections against verified rules and available receptors."""
    rules = rules_config or load_rules()
    metric_crs = rules.get("metric_crs", "EPSG:32643")
    distance_fn, method_label = _make_metric_distance_fn(metric_crs)

    if boundary_geojson is None and DEFAULT_BOUNDARY_PATH.is_file():
        boundary_geojson = json.loads(DEFAULT_BOUNDARY_PATH.read_text(encoding="utf-8"))
    boundaries = StateBoundaries(boundary_geojson) if boundary_geojson else None

    receptors = (receptors_geojson or {}).get("features", [])
    kilns = detections_geojson.get("features", [])
    rule_map = {r["rule_id"]: r for r in rules["rules"]}

    screened_features = []
    potential_violation_count = 0

    for idx, kiln in enumerate(kilns):
        props = dict(kiln.get("properties", {}))
        geom = kiln["geometry"]
        lon, lat = _geometry_centroid_lonlat(geom)

        inside_state_iso = None
        boundary_note = None
        if boundaries is not None:
            iso, state_name, issue = boundaries.locate(lon, lat, guard=0.001)
            if iso is not None:
                inside_state_iso = iso
                boundary_note = f"{state_name} ({iso})" + (" [near boundary]" if issue else "")

        triggers = []

        # 1. Jurisdiction prohibition (Delhi NCT)
        dpcc_rule = rule_map.get("DPCC_MPD_DELHI_PROHIBITED")
        if dpcc_rule and inside_state_iso == dpcc_rule["applies_inside_state_iso"]:
            triggers.append(
                {
                    "rule_id": dpcc_rule["rule_id"],
                    "authority": dpcc_rule["authority"],
                    "flag": REQUIRED_FLAG_PHRASE,
                    "reason": "Candidate centroid falls within IN-DL research boundary (DPCC prohibited category notice).",
                    "caveat": dpcc_rule["caveat"],
                }
            )

        # 2. Habitation & fruit orchard distance
        hab_rule = rule_map.get("MOEFCC_GSR_143E_HABITATION_ORCHARD")
        nearest_receptor = None
        if hab_rule and receptors:
            allowed_cats = set(hab_rule["receptor_categories"])
            threshold_m = float(hab_rule["threshold_m"])
            for rec in receptors:
                rec_cat = rec.get("properties", {}).get("category")
                if rec_cat not in allowed_cats:
                    continue
                d_m = distance_fn(geom, rec["geometry"])
                if nearest_receptor is None or d_m < nearest_receptor["distance_m"]:
                    nearest_receptor = {
                        "receptor_id": rec.get("id"),
                        "category": rec_cat,
                        "name": rec.get("properties", {}).get("name") or "",
                        "distance_m": d_m,
                    }
            if nearest_receptor is not None and nearest_receptor["distance_m"] < threshold_m:
                triggers.append(
                    {
                        "rule_id": hab_rule["rule_id"],
                        "authority": hab_rule["authority"],
                        "flag": REQUIRED_FLAG_PHRASE,
                        "measured_distance_m": nearest_receptor["distance_m"],
                        "threshold_m": threshold_m,
                        "reason": (
                            f"Nearest OSM {nearest_receptor['category']} is "
                            f"{nearest_receptor['distance_m']} m away (< {threshold_m} m)."
                        ),
                        "caveat": hab_rule["caveat"],
                    }
                )

        # 3. Inter-kiln distance
        inter_rule = rule_map.get("MOEFCC_GSR_143E_INTER_KILN")
        nearest_kiln = None
        if inter_rule and len(kilns) > 1:
            threshold_m = float(inter_rule["threshold_m"])
            for j, other in enumerate(kilns):
                if j == idx:
                    continue
                d_m = distance_fn(geom, other["geometry"])
                if nearest_kiln is None or d_m < nearest_kiln["distance_m"]:
                    nearest_kiln = {
                        "kiln_id": other.get("properties", {}).get("kiln_id") or other.get("id") or f"kiln-{j+1}",
                        "distance_m": d_m,
                    }
            if nearest_kiln is not None and nearest_kiln["distance_m"] < threshold_m:
                triggers.append(
                    {
                        "rule_id": inter_rule["rule_id"],
                        "authority": inter_rule["authority"],
                        "flag": REQUIRED_FLAG_PHRASE,
                        "measured_distance_m": nearest_kiln["distance_m"],
                        "threshold_m": threshold_m,
                        "reason": (
                            f"Nearest detected kiln ({nearest_kiln['kiln_id']}) is "
                            f"{nearest_kiln['distance_m']} m away (< {threshold_m} m)."
                        ),
                        "caveat": inter_rule["caveat"],
                    }
                )

        # 4. Technology class review
        tech_rule = rule_map.get("MOEFCC_GSR_143E_TECH_REVIEW")
        cls_name = props.get("class_name")
        if tech_rule and cls_name in tech_rule.get("flagged_classes", []):
            triggers.append(
                {
                    "rule_id": tech_rule["rule_id"],
                    "authority": tech_rule["authority"],
                    "flag": REQUIRED_FLAG_PHRASE,
                    "reason": f"Predicted class '{cls_name}' is not Zig-Zag; technology/consent review needed.",
                    "caveat": tech_rule["caveat"],
                }
            )

        if triggers:
            potential_violation_count += 1
            overall_status = REQUIRED_FLAG_PHRASE
        elif not receptors:
            overall_status = "no trigger on supplied detections; OSM receptors absent (not proof of compliance)"
        else:
            overall_status = "no rule trigger in available OSM/boundary data (not proof of compliance)"

        props.update(
            {
                "jurisdiction_match": boundary_note or "outside IN-DL research boundary",
                "inside_delhi_nct_research_boundary": inside_state_iso == "IN-DL",
                "nearest_habitation_or_orchard": nearest_receptor,
                "nearest_detected_kiln": nearest_kiln,
                "receptor_data_present": bool(receptors),
                "measurement_method": method_label,
                "triggered_rules": triggers,
                "compliance_status": overall_status,
                "disclaimer": (
                    "Automated spatial screening only. Missing OSM receptors or satellite "
                    "appearance never establish compliance, fuel, permits, or legal violation."
                ),
            }
        )
        screened_features.append(
            {
                "type": "Feature",
                "id": kiln.get("id", f"kiln-{idx+1:04d}"),
                "geometry": geom,
                "properties": props,
            }
        )

    return {
        "type": "FeatureCollection",
        "name": "screened_kiln_detections",
        "metadata": {
            "crs": "EPSG:4326",
            "measurement_method": method_label,
            "metric_crs": metric_crs,
            "total_detections": len(screened_features),
            "flagged_potential_violations": potential_violation_count,
            "receptor_count": len(receptors),
            "rules_jurisdiction": rules["jurisdiction"],
            "disclaimers": rules["mandatory_disclaimers"],
        },
        "features": screened_features,
    }
