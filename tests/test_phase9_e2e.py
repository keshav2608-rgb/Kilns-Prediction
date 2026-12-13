from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kiln_monitor.app import run_screening_payload
from kiln_monitor.geo_export import detections_to_geojson
from kiln_monitor.inference import AffineTransform, run_tiled_inference
from kiln_monitor.rules import REQUIRED_FLAG_PHRASE


class _DummyRaster:
    def __init__(self, h, w):
        self.shape = (h, w, 3)

    def __getitem__(self, item):
        ys, xs = item
        return _DummyRaster(ys.stop - ys.start, xs.stop - xs.start)


class Phase9EndToEndTests(unittest.TestCase):
    def test_end_to_end_tiled_inference_to_geojson_to_compliance_screening(self):
        # Raster placed inside Delhi NCT (28.65, 77.20)
        affine = AffineTransform(
            a=0.0001, b=0.0, c=77.1900, d=0.0, e=-0.0001, f=28.6600, crs="EPSG:4326"
        )

        def predictor(patch):
            return [
                {
                    "class_id": 1,
                    "class_name": "FCBK",
                    "confidence": 0.79,
                    "pixel_corners": [(20.0, 20.0), (26.0, 20.0), (26.0, 28.0), (20.0, 28.0)],
                }
            ]

        inf = run_tiled_inference(_DummyRaster(128, 128), affine, predictor, tile_size=128, stride=96)
        geojson = detections_to_geojson(inf["deduplicated_detections"])
        screened = run_screening_payload({"detections": geojson})

        self.assertEqual(len(screened["features"]), 1)
        props = screened["features"][0]["properties"]
        self.assertTrue(props["inside_delhi_nct_research_boundary"])
        self.assertEqual(props["compliance_status"], REQUIRED_FLAG_PHRASE)
        rule_ids = {t["rule_id"] for t in props["triggered_rules"]}
        self.assertIn("DPCC_MPD_DELHI_PROHIBITED", rule_ids)
        self.assertIn("MOEFCC_GSR_143E_TECH_REVIEW", rule_ids)
