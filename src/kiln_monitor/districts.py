"""Assign district names only from supplied, attributed polygon boundaries."""
import json
from pathlib import Path
from shapely.geometry import shape


def assign_districts(collection, boundary_path):
    if not boundary_path:
        return collection
    boundaries = json.loads(Path(boundary_path).read_text(encoding='utf-8'))
    if not boundaries.get('metadata', {}).get('source_url'):
        raise ValueError('District boundaries require metadata.source_url')
    polygons = [(shape(f['geometry']), f['properties']['district']) for f in boundaries['features']]
    for feature in collection['features']:
        center = shape(feature['geometry']).centroid
        matches = [name for poly, name in polygons if poly.covers(center)]
        feature['properties']['district'] = matches[0] if len(matches) == 1 else 'Unknown — outside/ambiguous district boundaries'
        feature['properties']['district_source'] = boundaries['metadata']['source_url']
    return collection
