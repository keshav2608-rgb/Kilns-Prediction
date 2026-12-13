from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kiln_monitor.receptors import overpass_elements_to_geojson
from kiln_monitor.rules import REQUIRED_FLAG_PHRASE, load_rules
from kiln_monitor.screening import screen_detections


def _square_feature(fid, lon, lat, cls_name="Zigzag", conf=0.85, d=0.0005):
    ring = [
        [lon - d, lat - d],
        [lon + d, lat - d],
        [lon + d, lat + d],
        [lon - d, lat + d],
        [lon - d, lat - d],
    ]
    return {
        "type": "Feature",
        "id": fid,
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"kiln_id": fid, "class_name": cls_name, "confidence": conf},
    }


class Phase7ScreeningTests(unittest.TestCase):
    def test_rules_config_enforces_exact_flag_phrase_and_thresholds(self):
        cfg = load_rules()
        self.assertEqual(cfg["required_flag_phrase"], REQUIRED_FLAG_PHRASE)
        ids = {r["rule_id"]: r for r in cfg["rules"]}
        self.assertEqual(ids["MOEFCC_GSR_143E_HABITATION_ORCHARD"]["threshold_m"], 800.0)
        self.assertEqual(ids["MOEFCC_GSR_143E_INTER_KILN"]["threshold_m"], 1000.0)

    def test_overpass_conversion_preserves_odbl_and_categories(self):
        payload = {
            "elements": [
                {"type": "node", "id": 1, "lat": 28.70, "lon": 77.10, "tags": {"place": "village", "name": "TestGram"}},
                {"type": "way", "id": 2, "geometry": [{"lat": 28.71, "lon": 77.11}, {"lat": 28.71, "lon": 77.12}, {"lat": 28.72, "lon": 77.12}], "tags": {"landuse": "orchard"}},
                {"type": "node", "id": 3, "lat": 28.73, "lon": 77.13, "tags": {"highway": "primary"}},
            ]
        }
        gj = overpass_elements_to_geojson(payload)
        self.assertEqual(len(gj["features"]), 2)
        self.assertIn("ODbL", gj["metadata"]["attribution"])

    def test_delhi_nct_boundary_triggers_dpcc_potential_violation(self):
        # 28.65, 77.20 is inside central Delhi NCT
        detections = {"type": "FeatureCollection", "features": [_square_feature("k1", 77.20, 28.65, "Zigzag")]}
        screened = screen_detections(detections)
        props = screened["features"][0]["properties"]
        self.assertTrue(props["inside_delhi_nct_research_boundary"])
        self.assertEqual(props["compliance_status"], REQUIRED_FLAG_PHRASE)
        self.assertTrue(any(t["rule_id"] == "DPCC_MPD_DELHI_PROHIBITED" for t in props["triggered_rules"]))

    def test_missing_receptors_never_claims_compliance(self):
        # 28.99, 77.02 is outside IN-DL (Sonipat area)
        detections = {"type": "FeatureCollection", "features": [_square_feature("k2", 77.02, 28.99, "Zigzag")]}
        screened = screen_detections(detections, receptors_geojson={"type": "FeatureCollection", "features": []})
        props = screened["features"][0]["properties"]
        self.assertFalse(props["inside_delhi_nct_research_boundary"])
        self.assertIn("not proof of compliance", props["compliance_status"])
        self.assertFalse(props["receptor_data_present"])

    def test_habitation_buffer_and_inter_kiln_buffer_triggers(self):
        # Place two Zigzag kilns 500 m apart outside IN-DL and a village 300 m from k1
        detections = {
            "type": "FeatureCollection",
            "features": [
                _square_feature("k1", 77.0200, 28.9900, "Zigzag"),
                _square_feature("k2", 77.0245, 28.9900, "Zigzag"),
            ],
        }
        receptors = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "r1",
                    "geometry": {"type": "Point", "coordinates": [77.0200, 28.9927]},
                    "properties": {"category": "habitation_proxy", "name": "ProxyVillage"},
                }
            ],
        }
        screened = screen_detections(detections, receptors_geojson=receptors)
        p1 = screened["features"][0]["properties"]
        rule_ids = {t["rule_id"] for t in p1["triggered_rules"]}
        self.assertIn("MOEFCC_GSR_143E_HABITATION_ORCHARD", rule_ids)
        self.assertIn("MOEFCC_GSR_143E_INTER_KILN", rule_ids)
        self.assertEqual(p1["compliance_status"], REQUIRED_FLAG_PHRASE)
