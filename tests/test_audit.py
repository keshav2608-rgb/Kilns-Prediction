import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock
import tempfile

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from kiln_monitor.audit import box_stats, crosscheck, haversine, parse_name, parse_obb
from kiln_monitor import audit as audit_module


class AnnotationTests(unittest.TestCase):
    def test_real_observed_record_cross_format(self):
        line = "1 0.665175 0.547922 0.692962 0.544470 0.683815 0.480440 0.656028 0.483892"
        row = {"dota_label": ["85.14 70.13 88.7 69.69 87.53 61.5 83.97 61.94 FCBK 0"],
               "yolo_aa_label": ["1 0.674495 0.514181 0.036934 0.067482"]}
        self.assertEqual(crosscheck(row, [parse_obb(line)]), [])

    def test_normalised_to_pixel_size(self):
        _, points = parse_obb("0 0.25 0.25 0.5 0.25 0.5 0.375 0.25 0.375")
        stats = box_stats(points)
        self.assertEqual(stats["area_px2"], 512)
        self.assertEqual(stats["short_side_px"], 16)
        self.assertEqual(stats["long_side_px"], 32)
        self.assertAlmostEqual(stats["enclosing_rectangle_iou"], 1)

    def test_skewed_quad_rectangle_conversion_loss(self):
        # A synthetic parallelogram is valid but differs from a rotated rectangle.
        _, points = parse_obb("0 0.1 0.1 0.3 0.1 0.4 0.3 0.2 0.3")
        self.assertLess(box_stats(points)["enclosing_rectangle_iou"], 0.9)

    def test_invalid_annotations_rejected(self):
        for line in ["0 1 2", "3 0 0 1 0 1 1 0 1", "0 nan 0 1 0 1 1 0 1",
                     "0 -0.1 0 1 0 1 1 0 1", "0 0 0 1 1 1 0 0 1", "0 0 0 0 0 0 0 0 0"]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_obb(line)

    def test_reversed_winding_valid(self):
        self.assertEqual(parse_obb("2 0 1 1 1 1 0 0 0")[0], 2)

    def test_corrupt_alternative_format_detected(self):
        box = parse_obb("1 0 0 1 0 1 1 0 1")
        row = {"dota_label": ["0 0 128 0 128 128 0 128 FCBK 0"],
               "yolo_aa_label": ["1 0.5 0.5 0.1 1"]}
        self.assertIn("aabb_mismatch", crosscheck(row, [box]))

    def test_filename_coordinate_order(self):
        self.assertEqual(parse_name("20.8635_73.0883.png"), (20.8635, 73.0883))
        with self.assertRaises(ValueError):
            parse_name("20.8635,73.0883.png")

    def test_exploratory_distance(self):
        self.assertEqual(haversine(28, 77, 28, 77), 0)
        self.assertAlmostEqual(haversine(0, 0, 0, 1), 111195.08, places=1)


class ProtectedTestIntegration(unittest.TestCase):
    def test_audit_projects_only_test_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'artifacts').mkdir()
            payload = io.BytesIO()
            Image.new('RGB', (128, 128), 'black').save(payload, format='PNG')
            files = []
            for index, split in enumerate(('train', 'val', 'test')):
                relative = f'data/{split}/{split}.parquet'
                path = root/relative
                path.parent.mkdir(parents=True)
                # Test bytes/labels are deliberately invalid and must never be read.
                row = {'image_name': f'28.000{index}_77.0000.png',
                       'image': b'NOT_AN_IMAGE' if split == 'test' else payload.getvalue(),
                       'dota_label': ['INVALID'] if split == 'test' else [],
                       'yolo_aa_label': ['INVALID'] if split == 'test' else [],
                       'yolo_obb_label': ['INVALID'] if split == 'test' else []}
                schema = pa.schema([('image_name', pa.string()), ('image', pa.binary()),
                                    *[(key, pa.list_(pa.string())) for key in
                                      ('dota_label', 'yolo_aa_label', 'yolo_obb_label')]])
                pq.write_table(pa.Table.from_pylist([row], schema=schema), path)
                files.append({'path': relative})
            (root/'artifacts/dataset_manifest.json').write_text(json.dumps({'revision': 'fixture', 'files': files}))
            original = pq.ParquetFile
            protected_calls = []
            def checked_file(path):
                parquet = original(path)
                if path.parent.name == 'test':
                    proxy = mock.Mock(wraps=parquet)
                    def checked_batches(*args, **kwargs):
                        self.assertEqual(kwargs['columns'], ['image_name'])
                        protected_calls.append(kwargs['columns'])
                        return parquet.iter_batches(*args, **kwargs)
                    proxy.iter_batches.side_effect = checked_batches
                    proxy.schema_arrow = parquet.schema_arrow
                    proxy.metadata = parquet.metadata
                    proxy.num_row_groups = parquet.num_row_groups
                    return proxy
                return parquet
            with mock.patch.object(audit_module.pq, 'ParquetFile', side_effect=checked_file):
                report = audit_module.audit(root, root/'artifacts/audit')
            self.assertEqual(protected_calls, [['image_name']])
            self.assertNotIn('image_specs', report['splits']['test'])
            self.assertEqual(report['splits']['train']['negative_rows'], 1)
            self.assertTrue((root/'artifacts/audit/audit.json').exists())


if __name__ == "__main__":
    unittest.main()
