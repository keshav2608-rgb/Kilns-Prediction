from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kiln_monitor.app import (
    STATIC_DIR,
    build_illustrative_screening_fixture,
    load_benchmark_summary,
    run_screening_payload,
)
from kiln_monitor.rules import REQUIRED_FLAG_PHRASE


class Phase8AppTests(unittest.TestCase):
    def test_static_frontend_assets_exist_and_include_required_disclaimers(self):
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn(REQUIRED_FLAG_PHRASE, html)
        self.assertIn("prefers-reduced-motion", css)
        self.assertIn("ODbL", html)
        self.assertIn("/api/screen", js)

    def test_illustrative_fixture_is_explicitly_labelled_and_screened(self):
        fx = build_illustrative_screening_fixture()
        screened = fx["screened"]
        self.assertTrue(screened["metadata"]["is_synthetic_fixture"])
        self.assertGreaterEqual(screened["metadata"]["flagged_potential_violations"], 1)
        for feat in screened["features"]:
            if feat["properties"]["triggered_rules"]:
                self.assertEqual(feat["properties"]["compliance_status"], REQUIRED_FLAG_PHRASE)

    def test_run_screening_payload_validates_geojson_input(self):
        with self.assertRaises(ValueError):
            run_screening_payload({"type": "NotFeatureCollection"})

        valid = run_screening_payload(
            {
                "detections": {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "id": "d1",
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [[[77.20, 28.65], [77.201, 28.65], [77.201, 28.651], [77.20, 28.651], [77.20, 28.65]]],
                            },
                            "properties": {"kiln_id": "d1", "class_name": "Zigzag", "confidence": 0.9},
                        }
                    ],
                }
            }
        )
        self.assertEqual(valid["features"][0]["properties"]["compliance_status"], REQUIRED_FLAG_PHRASE)

    def test_benchmark_summary_reports_sealed_test_status(self):
        summary = load_benchmark_summary()
        self.assertEqual(summary["selected_model"], "baseline_256_seed42")
        self.assertFalse(summary["test_isolation"]["test_evaluated_in_phase5"])

    def test_fastapi_routes_and_geotiff_validation(self):
        from fastapi.testclient import TestClient
        from kiln_monitor.app import create_app

        client = TestClient(create_app())
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/api/val-preview").status_code, 200)
        empty_tif = client.post("/api/infer-geotiff?filename=empty.tif", content=b"")
        self.assertEqual(empty_tif.status_code, 400)
