from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from kiln_monitor.experiments import verify_baseline_arguments


class ExperimentControlTests(unittest.TestCase):
    def test_host_specific_model_path_is_checked_separately(self):
        self.assertTrue(verify_baseline_arguments(
            {'model':'/content/yolo11n-obb.pt','imgsz':256,'seed':42},
            {'model':'yolo11n-obb.pt','imgsz':256,'seed':42}))

    def test_changed_input_size_rejects_comparison(self):
        with self.assertRaisesRegex(ValueError, 'imgsz'):
            verify_baseline_arguments({'imgsz':128,'seed':42}, {'imgsz':256,'seed':42})

    def test_missing_optimizer_setting_is_not_assumed(self):
        with self.assertRaisesRegex(ValueError, 'nbs'):
            verify_baseline_arguments({'batch':32}, {'batch':32,'nbs':64})
