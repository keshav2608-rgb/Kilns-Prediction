"""Multi-date temporal kiln & encroachment monitoring utilities (Experiment D).

Distinguishes satellite-observed structural appearance changes from confirmed
operational, legal, or active kiln status.
"""

from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
import numpy as np

from .inference import polygon_iou


def _polygon_area_m2(geom_dict, crs_epsg="EPSG:32643"):
    tr = Transformer.from_crs("EPSG:4326", crs_epsg, always_xy=True)
    projected = transform(tr.transform, shape(geom_dict))
    return float(projected.area)


def _ring_lonlat(geom_dict):
    coords = geom_dict.get("coordinates", [[]])[0]
    return [(float(p[0]), float(p[1])) for p in coords[:-1]] if len(coords) > 1 else []


def compare_temporal_detections(
    features_t1,
    features_t2,
    date_t1,
    date_t2,
    iou_threshold=0.25,
    expansion_ratio=1.25,
    contraction_ratio=0.75,
    metric_crs="EPSG:32643",
):
    """Match kiln polygons between t1 and t2 and classify structural appearance changes."""
    if expansion_ratio <= 1.0 or not (0.0 < contraction_ratio < 1.0):
        raise ValueError("Invalid expansion/contraction ratio thresholds")

    t1_polys = [_ring_lonlat(f["geometry"]) for f in features_t1]
    t2_polys = [_ring_lonlat(f["geometry"]) for f in features_t2]
    used_t2 = set()
    events = []
    counts = {
        "persistent": 0,
        "expanded": 0,
        "contracted": 0,
        "apparent_disappearance": 0,
        "newly_observed": 0,
    }

    for idx1, f1 in enumerate(features_t1):
        id1 = f1.get("properties", {}).get("kiln_id") or f1.get("id") or f"t1-{idx1}"
        best_j = None
        best_iou = 0.0
        for idx2, poly2 in enumerate(t2_polys):
            if idx2 in used_t2:
                continue
            iou = polygon_iou(t1_polys[idx1], poly2)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_j = idx2

        area1 = _polygon_area_m2(f1["geometry"], crs_epsg=metric_crs)
        if best_j is None:
            counts["apparent_disappearance"] += 1
            events.append(
                {
                    "change_type": "apparent_disappearance",
                    "kiln_id_t1": id1,
                    "kiln_id_t2": None,
                    "date_t1": date_t1,
                    "date_t2": date_t2,
                    "matched_iou": 0.0,
                    "area_ratio": None,
                    "caveat": "structural_appearance_change_only_not_operational_status",
                }
            )
        else:
            used_t2.add(best_j)
            f2 = features_t2[best_j]
            id2 = f2.get("properties", {}).get("kiln_id") or f2.get("id") or f"t2-{best_j}"
            area2 = _polygon_area_m2(f2["geometry"], crs_epsg=metric_crs)
            ratio = (area2 / area1) if area1 > 0 else 1.0
            if ratio >= expansion_ratio:
                ctype = "expanded"
            elif ratio <= contraction_ratio:
                ctype = "contracted"
            else:
                ctype = "persistent"
            counts[ctype] += 1
            events.append(
                {
                    "change_type": ctype,
                    "kiln_id_t1": id1,
                    "kiln_id_t2": id2,
                    "date_t1": date_t1,
                    "date_t2": date_t2,
                    "matched_iou": round(best_iou, 4),
                    "area_ratio": round(ratio, 4),
                    "caveat": "structural_appearance_change_only_not_operational_status",
                }
            )

    for idx2, f2 in enumerate(features_t2):
        if idx2 in used_t2:
            continue
        id2 = f2.get("properties", {}).get("kiln_id") or f2.get("id") or f"t2-{idx2}"
        counts["newly_observed"] += 1
        events.append(
            {
                "change_type": "newly_observed",
                "kiln_id_t1": None,
                "kiln_id_t2": id2,
                "date_t1": date_t1,
                "date_t2": date_t2,
                "matched_iou": 0.0,
                "area_ratio": None,
                "caveat": "structural_appearance_change_only_not_operational_status",
            }
        )

    return {
        "date_t1": date_t1,
        "date_t2": date_t2,
        "counts": counts,
        "events": events,
    }


def compute_spectral_change_metrics(ndvi_t1, ndvi_t2, ndbi_t1, ndbi_t2, clear_mask=None):
    """Compute clear-pixel mean ΔNDVI and ΔNDBI across two co-registered dates."""
    valid = (
        np.isfinite(ndvi_t1)
        & np.isfinite(ndvi_t2)
        & np.isfinite(ndbi_t1)
        & np.isfinite(ndbi_t2)
    )
    if clear_mask is not None:
        valid &= np.asarray(clear_mask, dtype=bool)
    if not valid.any():
        return {"valid_pixels": 0, "mean_delta_ndvi": None, "mean_delta_ndbi": None}
    return {
        "valid_pixels": int(valid.sum()),
        "mean_delta_ndvi": round(float(np.mean(ndvi_t2[valid] - ndvi_t1[valid])), 5),
        "mean_delta_ndbi": round(float(np.mean(ndbi_t2[valid] - ndbi_t1[valid])), 5),
    }


def detect_receptor_encroachment(kilns_geojson, receptors_t1, receptors_t2, threshold_m=800.0, metric_crs="EPSG:32643"):
    """Identify existing kilns whose nearest habitation/building receptor crossed inside `threshold_m` between t1 and t2."""
    tr = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)

    def _min_dist(k_geom, recs):
        ks = transform(tr.transform, shape(k_geom))
        dists = [ks.distance(transform(tr.transform, shape(r["geometry"]))) for r in recs]
        return float(min(dists)) if dists else None

    r1 = (receptors_t1 or {}).get("features", [])
    r2 = (receptors_t2 or {}).get("features", [])
    encroachments = []
    for k in kilns_geojson.get("features", []):
        d1 = _min_dist(k["geometry"], r1)
        d2 = _min_dist(k["geometry"], r2)
        if (d1 is None or d1 >= threshold_m) and (d2 is not None and d2 < threshold_m):
            encroachments.append(
                {
                    "kiln_id": k.get("properties", {}).get("kiln_id") or k.get("id"),
                    "distance_t1_m": round(d1, 2) if d1 is not None else None,
                    "distance_t2_m": round(d2, 2),
                    "threshold_m": float(threshold_m),
                    "status": "new_receptor_encroachment_within_threshold",
                }
            )
    return encroachments
