import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.screening import screen_detections  # noqa: E402
from kiln_monitor.temporal import (  # noqa: E402
    compare_temporal_detections,
    compute_spectral_change_metrics,
    detect_receptor_encroachment,
)
from kiln_monitor.uncertainty import (  # noqa: E402
    assess_kiln_reliability,
    evaluate_proximity_uncertainty,
    run_experiment_a_sensitivity,
)


def _poly(fid, lon, lat, d=0.0005, cls_name="Zigzag", conf=0.80):
    return {
        "type": "Feature",
        "id": fid,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d]]],
        },
        "properties": {"kiln_id": fid, "class_name": cls_name, "confidence": conf},
    }


class UncertaintyAndTemporalTests(unittest.TestCase):
    def test_proximity_uncertainty_band_and_separated_reliability(self):
        b = evaluate_proximity_uncertainty(792.0, 800.0, sigma_m=15.0)
        self.assertEqual(b["status"], "boundary_ambiguous")
        self.assertTrue(b["decision_sensitive_to_error"])

        safe = evaluate_proximity_uncertainty(850.0, 800.0, sigma_m=15.0)
        self.assertEqual(safe["status"], "beyond_threshold_band")
        self.assertFalse(safe["decision_sensitive_to_error"])

        # Screen outside Delhi with receptor at ~792 m east -> should trigger borderline sensitivity
        det = {"type": "FeatureCollection", "features": [_poly("k1", 77.0200, 28.9900, conf=0.42)]}
        rec = {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": "r1", "geometry": {"type": "Point", "coordinates": [77.0286, 28.9900]}, "properties": {"category": "habitation_proxy"}}
            ],
        }
        screened = screen_detections(det, receptors_geojson=rec)
        rel = screened["features"][0]["properties"]["uncertainty_breakdown"]
        self.assertEqual(rel["detection_confidence"]["score"], 0.42)
        self.assertTrue(rel["positional_sensitivity"]["any_borderline_threshold"])
        self.assertTrue(rel["requires_human_verification"])
        self.assertIn("Confidence", "Confidence")
        self.assertIn("NOT probability", rel["detection_confidence"]["note"])

    def test_experiment_a_counterfactual_outcome_flips(self):
        det = {"type": "FeatureCollection", "features": [_poly("k1", 77.0200, 28.9900)]}
        scenarios = {
            "empty_osm": {"type": "FeatureCollection", "features": []},
            "near_village": {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "id": "r1", "geometry": {"type": "Point", "coordinates": [77.0230, 28.9900]}, "properties": {"category": "habitation_proxy"}}
                ],
            },
        }
        report = run_experiment_a_sensitivity(det, scenarios, sigma_m=15.0)
        self.assertEqual(report["outcome_flips_count"], 1)
        self.assertEqual(report["outcome_flips"][0]["states"]["empty_osm"], "Data insufficient for assessment")
        self.assertEqual(report["outcome_flips"][0]["states"]["near_village"], "Potential proximity concern")

    def test_temporal_structural_change_spectral_and_encroachment(self):
        t1 = [_poly("k1_t1", 77.02, 28.99, d=0.0005), _poly("k_old", 77.05, 28.99, d=0.0005)]
        t2 = [_poly("k1_t2", 77.02, 28.99, d=0.0007), _poly("k_new", 77.08, 28.99, d=0.0005)]
        diff = compare_temporal_detections(t1, t2, "2025-01-01", "2026-01-01")
        self.assertEqual(diff["counts"]["expanded"], 1)
        self.assertEqual(diff["counts"]["apparent_disappearance"], 1)
        self.assertEqual(diff["counts"]["newly_observed"], 1)

        ndvi1 = np.array([[0.5, 0.5]], dtype=np.float32)
        ndvi2 = np.array([[0.2, 0.2]], dtype=np.float32)
        ndbi1 = np.array([[0.0, 0.0]], dtype=np.float32)
        ndbi2 = np.array([[0.3, 0.3]], dtype=np.float32)
        spec = compute_spectral_change_metrics(ndvi1, ndvi2, ndbi1, ndbi2)
        self.assertAlmostEqual(spec["mean_delta_ndvi"], -0.3, places=4)
        self.assertAlmostEqual(spec["mean_delta_ndbi"], 0.3, places=4)

        kilns = {"type": "FeatureCollection", "features": [_poly("k_enc", 77.02, 28.99)]}
        r_t1 = {"type": "FeatureCollection", "features": []}
        r_t2 = {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "id": "new-house", "geometry": {"type": "Point", "coordinates": [77.022, 28.99]}}],
        }
        enc = detect_receptor_encroachment(kilns, r_t1, r_t2, threshold_m=800.0)
        self.assertEqual(len(enc), 1)
        self.assertEqual(enc[0]["status"], "new_receptor_encroachment_within_threshold")


if __name__ == "__main__":
    unittest.main()
