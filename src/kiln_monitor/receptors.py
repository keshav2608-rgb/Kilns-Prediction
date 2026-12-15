"""OpenStreetMap Overpass receptor extraction with ODbL attribution and caveats."""

import json
from datetime import datetime, timezone
from pathlib import Path

import requests

OSM_ATTRIBUTION = "© OpenStreetMap contributors (ODbL)"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def build_overpass_query(south, west, north, east):
    """Build a read-only Overpass QL query for habitation proxies, buildings, roads, orchards, and sensitive sites."""
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise ValueError("Invalid bounding box coordinates")
    bbox = f"{south},{west},{north},{east}"
    return (
        f"[out:json][timeout:60];("
        f'way["landuse"="residential"]({bbox});'
        f'relation["landuse"="residential"]({bbox});'
        f'way["building"~"^(residential|house|apartments|detached)$"]({bbox});'
        f'node["place"~"^(village|town|suburb|neighbourhood|hamlet)$"]({bbox});'
        f'way["landuse"="orchard"]({bbox});'
        f'relation["landuse"="orchard"]({bbox});'
        f'node["amenity"~"^(school|hospital|clinic)$"]({bbox});'
        f'way["amenity"~"^(school|hospital|clinic)$"]({bbox});'
        f'relation["amenity"~"^(school|hospital|clinic)$"]({bbox});'
        f'way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"]({bbox});'
        f");out center geom;"
    )


def _classify_element(tags, elem_type=None):
    if tags.get("landuse") == "orchard":
        return "fruit_orchard"
    if tags.get("amenity") in ("school", "hospital", "clinic"):
        return "sensitive_receptor"
    if tags.get("building") in ("residential", "house", "apartments", "detached"):
        return "residential_building"
    if elem_type == "way" and tags.get("highway") in ("motorway", "trunk", "primary", "secondary", "tertiary"):
        return "road_network"
    if tags.get("landuse") == "residential" or tags.get("place") in (
        "village",
        "town",
        "suburb",
        "neighbourhood",
        "hamlet",
    ):
        return "habitation_proxy"
    return None


def overpass_elements_to_geojson(overpass_payload):
    """Convert raw Overpass JSON elements into an EPSG:4326 GeoJSON FeatureCollection."""
    if overpass_payload.get('remark'):
        raise ValueError('Overpass reported an incomplete/error response: ' + overpass_payload['remark'])
    if not isinstance(overpass_payload.get('elements'), list):
        raise ValueError('Overpass response has no elements array')
    features = []
    for elem in overpass_payload.get("elements", []):
        tags = elem.get("tags", {})
        category = _classify_element(tags, elem_type=elem.get("type"))
        if category is None:
            continue

        geom = None
        if elem.get("type") == "node" and "lat" in elem and "lon" in elem:
            geom = {"type": "Point", "coordinates": [float(elem["lon"]), float(elem["lat"])]}
        elif elem.get('type') == 'relation':
            from shapely.geometry import LineString, mapping
            from shapely.ops import polygonize, unary_union
            outer, inner = [], []
            for member in elem.get('members', []):
                points = [(p['lon'], p['lat']) for p in member.get('geometry', [])]
                if len(points) >= 2:
                    (inner if member.get('role') == 'inner' else outer).append(LineString(points))
            if outer:
                merged = unary_union(list(polygonize(unary_union(outer))))
                if inner:
                    merged = merged.difference(unary_union(list(polygonize(unary_union(inner)))))
                if not merged.is_empty:
                    geom = mapping(merged)
        elif category == "road_network" and "geometry" in elem and len(elem["geometry"]) >= 2:
            coords = [[float(pt["lon"]), float(pt["lat"])] for pt in elem["geometry"]]
            geom = {"type": "LineString", "coordinates": coords}
        elif "geometry" in elem and len(elem["geometry"]) >= 3:
            ring = [[float(pt["lon"]), float(pt["lat"])] for pt in elem["geometry"]]
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            if len(ring) >= 4:
                geom = {"type": "Polygon", "coordinates": [ring]}
        if geom is None and "center" in elem:
            c = elem["center"]
            geom = {"type": "Point", "coordinates": [float(c["lon"]), float(c["lat"])]}
        if geom is None:
            continue

        features.append(
            {
                "type": "Feature",
                "id": f"osm-{elem.get('type')}-{elem.get('id')}",
                "geometry": geom,
                "properties": {
                    "osm_type": elem.get("type"),
                    "osm_id": elem.get("id"),
                    "category": category,
                    "name": tags.get("name", ""),
                    "landuse": tags.get("landuse"),
                    "place": tags.get("place"),
                    "amenity": tags.get("amenity"),
                    "attribution": OSM_ATTRIBUTION,
                    "geometry_role": "point proxy" if geom['type'] == 'Point' else "mapped boundary proxy",
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "name": "osm_receptors",
        "metadata": {
            "crs": "EPSG:4326",
            "attribution": OSM_ATTRIBUTION,
            "limitation": (
                "Crowd-sourced OSM proxy layer. Missing OSM receptors never establish "
                "compliance; individual features are not legal habitation definitions."
            ),
            "feature_count": len(features),
        },
        "features": features,
    }


def fetch_osm_receptors(south, west, north, east, endpoint=OVERPASS_URL, timeout=60):
    """Fetch OSM receptors from Overpass API and return GeoJSON."""
    query = build_overpass_query(south, west, north, east)
    response = requests.post(endpoint, data={"data": query}, timeout=timeout)
    response.raise_for_status()
    result = overpass_elements_to_geojson(response.json())
    result['metadata'].update(retrieved_at=datetime.now(timezone.utc).isoformat(),
        endpoint=endpoint, query=query, bbox=[west, south, east, north],
        query_status='complete_response_unverified_coverage')
    return result


def load_receptors_geojson(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("type") != "FeatureCollection":
        raise ValueError("Receptors file must be a GeoJSON FeatureCollection")
    return data
