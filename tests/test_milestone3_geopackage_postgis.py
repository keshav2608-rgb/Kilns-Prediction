import json
import sqlite3
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from shapely import wkb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.geo_export import write_geopackage  # noqa: E402
from kiln_monitor.receptors import build_overpass_query, overpass_elements_to_geojson  # noqa: E402
from kiln_monitor.screening import screen_detections  # noqa: E402


class Milestone3GeoPackageReceptorTests(unittest.TestCase):
    def test_write_geopackage_ogc_header_and_wkb_roundtrip(self):
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "kiln-0001",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [[77.02, 28.99], [77.021, 28.99], [77.021, 28.991], [77.02, 28.991], [77.02, 28.99]]
                        ],
                    },
                    "properties": {
                        "kiln_id": "kiln-0001",
                        "class_name": "Zigzag",
                        "confidence": 0.91,
                        "district": "North Delhi",
                        "compliance_status": "potential violation, needs field verification",
                        "assessment_state": "Potential proximity concern",
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            gpkg = Path(tmp) / "kilns.gpkg"
            write_geopackage(fc, gpkg, layer_name="kiln_detections")
            conn = sqlite3.connect(str(gpkg))
            try:
                app_id = conn.execute("PRAGMA application_id;").fetchone()[0]
                self.assertEqual(app_id, 0x47504B47)
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                self.assertTrue({"gpkg_spatial_ref_sys", "gpkg_contents", "gpkg_geometry_columns", "kiln_detections"}.issubset(tables))
                row = conn.execute("SELECT geom, kiln_id, assessment_state FROM kiln_detections").fetchone()
                magic, ver, flags, srs = struct.unpack("<2sBBi", row[0][:8])
                self.assertEqual((magic, ver, flags, srs), (b"GP", 0, 1, 4326))
                geom = wkb.loads(row[0][8:])
                self.assertEqual(geom.geom_type, "Polygon")
                self.assertEqual(row[1], "kiln-0001")
                self.assertEqual(row[2], "Potential proximity concern")
            finally:
                conn.close()

    def test_osm_buildings_schools_roads_and_five_assessment_states(self):
        q = build_overpass_query(28.80, 77.02, 28.91, 77.14)
        self.assertIn('building', q)
        self.assertIn('highway', q)
        self.assertIn('school', q)

        payload = {
            "elements": [
                {
                    "type": "node",
                    "id": 10,
                    "lat": 28.992,
                    "lon": 77.020,
                    "tags": {"amenity": "school", "name": "Govt Primary School"},
                },
                {
                    "type": "way",
                    "id": 20,
                    "geometry": [
                        {"lat": 28.995, "lon": 77.020},
                        {"lat": 28.995, "lon": 77.021},
                        {"lat": 28.996, "lon": 77.021},
                        {"lat": 28.995, "lon": 77.020},
                    ],
                    "tags": {"building": "residential"},
                },
                {
                    "type": "way",
                    "id": 30,
                    "geometry": [{"lat": 28.991, "lon": 77.018}, {"lat": 28.994, "lon": 77.025}],
                    "tags": {"highway": "secondary", "name": "Approach Road"},
                },
            ]
        }
        rec = overpass_elements_to_geojson(payload)
        cats = {f["properties"]["category"] for f in rec["features"]}
        self.assertEqual(cats, {"sensitive_receptor", "residential_building", "road_network"})
        road = [f for f in rec["features"] if f["properties"]["category"] == "road_network"][0]
        self.assertEqual(road["geometry"]["type"], "LineString")

        # 5-state verification in screening
        kiln_ok = {
            "type": "Feature",
            "id": "k-far",
            "geometry": {"type": "Polygon", "coordinates": [[[77.02, 28.99], [77.0202, 28.99], [77.0202, 28.9902], [77.02, 28.9902], [77.02, 28.99]]]},
            "properties": {"kiln_id": "k-far", "class_name": "Zigzag", "confidence": 0.9},
        }
        res_clean = screen_detections({"type": "FeatureCollection", "features": [kiln_ok]}, receptors_geojson=rec)
        props = res_clean["features"][0]["properties"]
        self.assertEqual(props["assessment_state"], "No proximity concern identified")
        self.assertEqual(props["nearest_sensitive_location"]["amenity"], "school")
        self.assertIsNotNone(props["nearest_residential_building"])
        self.assertIsNotNone(props["nearest_road"])

        res_missing = screen_detections({"type": "FeatureCollection", "features": [kiln_ok]}, receptors_geojson=None)
        self.assertEqual(res_missing["features"][0]["properties"]["assessment_state"], "Data insufficient for assessment")

        kiln_verified = {**kiln_ok, "properties": {**kiln_ok["properties"], "human_review": "Human verified"}}
        res_human = screen_detections({"type": "FeatureCollection", "features": [kiln_verified]}, receptors_geojson=rec)
        self.assertEqual(res_human["features"][0]["properties"]["assessment_state"], "Human verified")

    def test_api_export_geopackage_endpoint(self):
        import os
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from kiln_monitor.app import create_app

        with patch.dict(os.environ, {}, clear=True):
            client = TestClient(create_app())
            resp = client.get("/api/export?format=gpkg")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content[:15], b"SQLite format 3")


if __name__ == "__main__":
    unittest.main()
