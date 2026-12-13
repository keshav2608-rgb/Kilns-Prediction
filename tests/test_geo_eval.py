from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kiln_monitor.geo_eval import summarize_development_state_support, verify_split_leakage_guards


class GeoEvalTests(unittest.TestCase):
    def _row(self, split, part, state, lat, lon, sha="", box_count=""):
        return {
            "split": split,
            "image_name": f"{lat}_{lon}.png",
            "candidate_lat": str(lat),
            "candidate_lon": str(lon),
            "box_count": box_count,
            "image_sha256": sha,
            "state_iso": state,
            "state_name": state,
            "location_issue": "",
            "partition": part,
            "reason": "",
        }

    def test_clean_spatial_split_passes_leakage_guards(self):
        rows = [
            self._row("train", "train", "IN-UP", 26.8000, 80.9000, "sha1", "2"),
            self._row("val", "val", "IN-GJ", 23.0000, 72.5000, "sha2", "1"),
            self._row("test", "test", "IN-BR", 25.6000, 85.1000, "", ""),
        ]
        result = verify_split_leakage_guards(rows, guard_radius_m=2500)
        self.assertTrue(result["passed"])
        self.assertEqual(result["train_within_guard_of_val"], 0)
        self.assertEqual(result["dev_within_guard_of_any_original_test"], 0)

    def test_detects_cross_split_proximity_and_hash_leakage(self):
        rows = [
            self._row("train", "train", "IN-UP", 26.8000, 80.9000, "shared", "1"),
            self._row("val", "val", "IN-GJ", 26.8050, 80.9050, "shared", "1"),
            self._row("test", "test", "IN-BR", 25.6000, 85.1000, "", ""),
        ]
        result = verify_split_leakage_guards(rows, guard_radius_m=2500)
        self.assertFalse(result["passed"])
        self.assertEqual(result["shared_train_val_image_hashes"], 1)
        self.assertEqual(result["train_within_guard_of_val"], 1)

    def test_rejects_decoded_content_in_test_partition(self):
        rows = [
            self._row("train", "train", "IN-UP", 26.8000, 80.9000, "sha1", "1"),
            self._row("test", "test", "IN-BR", 25.6000, 85.1000, "leaked_sha", "3"),
        ]
        result = verify_split_leakage_guards(rows, guard_radius_m=2500)
        self.assertFalse(result["passed"])
        self.assertTrue(result["test_rows_contain_decoded_content"])

    def test_summarize_development_state_support_reads_classes_and_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "dev.zip"
            with zipfile.ZipFile(zpath, "w") as z:
                z.writestr(
                    "development_index.csv",
                    "partition,state_iso,image_name\ntrain,IN-UP,26.8_80.9.png\nval,IN-GJ,23.0_72.5.png\n",
                )
                z.writestr("labels/train/26.8_80.9.txt", "0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n1 0.3 0.3 0.4 0.3 0.4 0.4 0.3 0.4\n")
                z.writestr("labels/val/23.0_72.5.txt", "")
            summary = summarize_development_state_support(zpath)
            self.assertEqual(len(summary), 2)
            train_row = [r for r in summary if r["partition"] == "train"][0]
            val_row = [r for r in summary if r["partition"] == "val"][0]
            self.assertEqual(train_row["CFCBK_boxes"], 1)
            self.assertEqual(train_row["FCBK_boxes"], 1)
            self.assertEqual(val_row["negative_tiles"], 1)
