import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.experiments import (  # noqa: E402
    build_few_shot_adaptation_split,
    build_multispectral_modalities,
)
from kiln_monitor.model_eval import evaluate_predictions_at_thresholds, parse_yolo_obb_line  # noqa: E402


class ExperimentsAndModelEvalTests(unittest.TestCase):
    def test_parse_and_threshold_sweep_metrics(self):
        cls_id, pts = parse_yolo_obb_line("1 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3", width=100, height=100)
        self.assertEqual(cls_id, 1)
        self.assertEqual(pts[0], (10.0, 10.0))

        samples = [
            {
                "image_name": "pos.png",
                "state_iso": "IN-GJ",
                "ground_truth": [(1, [(10, 10), (30, 10), (30, 30), (10, 30)])],
                "predictions": [
                    {
                        "class_id": 1,
                        "confidence": 0.60,
                        "pixel_corners": [(10, 10), (30, 10), (30, 30), (10, 30)],
                    },
                    {
                        "class_id": 2,
                        "confidence": 0.22,
                        "pixel_corners": [(60, 60), (70, 60), (70, 70), (60, 70)],
                    },
                ],
            },
            {
                "image_name": "neg.png",
                "state_iso": "IN-GJ",
                "ground_truth": [],
                "predictions": [
                    {
                        "class_id": 1,
                        "confidence": 0.30,
                        "pixel_corners": [(20, 20), (30, 20), (30, 30), (20, 30)],
                    }
                ],
            },
        ]
        sweep = evaluate_predictions_at_thresholds(samples, thresholds=(0.20, 0.50), iou_threshold=0.50)
        at_20 = sweep["0.20"]
        self.assertEqual((at_20["tp"], at_20["fp"], at_20["fn"]), (1, 2, 0))
        self.assertEqual(at_20["negative_tiles_with_unmatched_preds"], 1)
        self.assertAlmostEqual(at_20["mean_rotated_iou"], 1.0, places=4)

        at_50 = sweep["0.50"]
        self.assertEqual((at_50["tp"], at_50["fp"], at_50["fn"]), (1, 0, 0))
        self.assertEqual(at_50["f1"], 1.0)
        self.assertEqual(at_50["negative_tiles_with_unmatched_preds"], 0)

    def test_experiment_b_few_shot_and_experiment_c_modalities(self):
        rows = [{"image_name": f"img_{i}.png", "state_iso": "IN-GJ"} for i in range(120)]
        split = build_few_shot_adaptation_split(rows, target_state="IN-GJ", shots=20, seed=42)
        self.assertEqual(len(split["adaptation_train"]), 20)
        self.assertEqual(len(split["adaptation_eval"]), 100)
        self.assertFalse(set(split["adaptation_train"]) & set(split["adaptation_eval"]))
        with self.assertRaises(ValueError):
            build_few_shot_adaptation_split(rows, target_state="IN-BR", shots=10)

        cube = np.arange(6 * 16 * 16, dtype=np.float32).reshape(6, 16, 16)
        mods = build_multispectral_modalities(cube)
        self.assertEqual(mods["rgb"].shape, (3, 16, 16))
        self.assertEqual(mods["rgb_nir"].shape, (4, 16, 16))
        self.assertEqual(mods["multispectral_6ch"].shape, (6, 16, 16))


if __name__ == "__main__":
    unittest.main()
