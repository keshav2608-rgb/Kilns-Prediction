from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kiln_monitor.geo_export import detections_to_geojson, write_geojson
from kiln_monitor.inference import (
    AffineTransform,
    Detection,
    UltralyticsObbPredictor,
    deduplicate_detections,
    generate_windows,
    polygon_iou,
    run_tiled_inference,
)


class _DummyImage:
    def __init__(self, height, width):
        self.shape = (height, width, 3)

    def __getitem__(self, item):
        ys, xs = item
        h = ys.stop - ys.start
        w = xs.stop - xs.start
        return _DummyImage(h, w)


class Phase6InferenceTests(unittest.TestCase):
    def test_generate_windows_covers_trailing_edges(self):
        windows = generate_windows(width=200, height=150, tile_size=128, stride=96)
        self.assertEqual(windows[0], (0, 0, 128, 128))
        self.assertEqual(windows[-1], (72, 22, 200, 150))

    def test_rotated_polygon_iou_handles_identical_and_disjoint_quads(self):
        diamond = [(10.0, 0.0), (20.0, 10.0), (10.0, 20.0), (0.0, 10.0)]
        shifted = [(30.0, 0.0), (40.0, 10.0), (30.0, 20.0), (20.0, 10.0)]
        self.assertAlmostEqual(polygon_iou(diamond, diamond), 1.0, places=6)
        self.assertAlmostEqual(polygon_iou(diamond, shifted), 0.0, places=6)

    def test_tiled_inference_deduplicates_overlapping_seam_detections(self):
        # 200x128 image -> two windows: x=[0..128] and x=[72..200], overlapping on x=[72..128].
        # Place a true kiln centred at full-raster x=100, y=64 so both windows detect it.
        affine = AffineTransform(
            a=0.0001, b=0.0, c=77.1000, d=0.0, e=-0.0001, f=28.7000, crs="EPSG:4326"
        )
        calls = []

        def fake_predictor(patch):
            idx = len(calls)
            calls.append(patch.shape)
            if idx == 0:
                # Window x0=0 -> kiln at local x=[95..105], y=[60..68]
                return [{
                    "class_id": 2,
                    "class_name": "Zigzag",
                    "confidence": 0.91,
                    "pixel_corners": [(95.0, 60.0), (105.0, 60.0), (105.0, 68.0), (95.0, 68.0)],
                }]
            # Window x0=72 -> same kiln at local x=[23..33], y=[60..68] plus a separate kiln at x=[110..118]
            return [
                {
                    "class_id": 2,
                    "class_name": "Zigzag",
                    "confidence": 0.72,
                    "pixel_corners": [(23.5, 60.0), (33.5, 60.0), (33.5, 68.0), (23.5, 68.0)],
                },
                {
                    "class_id": 1,
                    "class_name": "FCBK",
                    "confidence": 0.80,
                    "pixel_corners": [(110.0, 20.0), (118.0, 20.0), (118.0, 28.0), (110.0, 28.0)],
                },
            ]

        result = run_tiled_inference(
            _DummyImage(128, 200), affine, fake_predictor, tile_size=128, stride=96, dedup_iou=0.5
        )
        self.assertEqual(result["windows"], 2)
        self.assertEqual(result["raw_detections"], 3)
        kept = result["deduplicated_detections"]
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0].confidence, 0.91)
        self.assertEqual(kept[0].world_corners[0], (77.1095, 28.694))

    def test_geojson_export_closes_rings_and_preserves_provenance(self):
        det = Detection(
            class_id=2,
            class_name="Zigzag",
            confidence=0.88,
            pixel_corners=[(0, 0), (10, 0), (10, 10), (0, 10)],
            world_corners=[(77.1, 28.7), (77.101, 28.7), (77.101, 28.699), (77.1, 28.699)],
            crs="EPSG:4326",
        )
        gj = detections_to_geojson([det])
        self.assertEqual(gj["type"], "FeatureCollection")
        self.assertEqual(len(gj["features"]), 1)
        ring = gj["features"][0]["geometry"]["coordinates"][0]
        self.assertEqual(ring[0], ring[-1])
        self.assertIn("requires screening", gj["features"][0]["properties"]["verification_status"])

        with tempfile.TemporaryDirectory() as tmp:
            out = write_geojson(gj, Path(tmp) / "out.geojson")
            self.assertTrue(out.is_file())

    def test_deduplicate_respects_class_id_when_class_agnostic_false(self):
        box = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        d1 = Detection(1, "FCBK", 0.9, box, box, "EPSG:4326")
        d2 = Detection(2, "Zigzag", 0.8, box, box, "EPSG:4326")
        self.assertEqual(len(deduplicate_detections([d1, d2], iou_threshold=0.5, class_agnostic=False)), 2)
        self.assertEqual(len(deduplicate_detections([d1, d2], iou_threshold=0.5, class_agnostic=True)), 1)

    def test_predictor_converts_rgb_ndarray_to_bgr_for_ultralytics(self):
        import numpy as np

        seen = {}

        class _FakeResult:
            obb = None

        class _FakeYOLO:
            def __init__(self, path):
                pass

            def predict(self, source, **kwargs):
                seen["source"] = source
                return [_FakeResult()]

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "dummy.pt"
            weights.write_bytes(b"weights")
            with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=_FakeYOLO)}):
                pred = UltralyticsObbPredictor(weights)
                rgb = np.array([[[10, 20, 30]]], dtype=np.uint8)
                self.assertEqual(pred(rgb), [])
                self.assertEqual(seen["source"][0, 0].tolist(), [30, 20, 10])
