from pathlib import Path
import csv
import json
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from kiln_monitor.spatial_split import NeighbourIndex, Ring, StateBoundaries, build_splits, partition


def rectangle(left=0, bottom=0, right=4, top=4):
    return [[left, bottom], [right, bottom], [right, top], [left, top], [left, bottom]]


def feature(rings=None, iso="IN-A"):
    return {"type": "Feature", "properties": {"shapeISO": iso, "shapeName": "Example"},
            "geometry": {"type": "Polygon", "coordinates": rings or [rectangle()]}}


def boundaries(features):
    return StateBoundaries({"type": "FeatureCollection", "features": features})


class BoundaryTests(unittest.TestCase):
    def test_point_inside_and_outside(self):
        layer = boundaries([feature()])
        self.assertEqual(layer.locate(2, 2, .05), ("IN-A", "Example", None))
        self.assertEqual(layer.locate(8, 2, .05)[2], "outside_mapped_states")

    def test_hole_excluded(self):
        layer = boundaries([feature([rectangle(), rectangle(1, 1, 2, 2)])])
        self.assertEqual(layer.locate(1.5, 1.5, .05)[2], "outside_mapped_states")

    def test_near_hole_boundary_quarantined(self):
        layer = boundaries([feature([rectangle(), rectangle(1, 1, 2, 2)])])
        self.assertEqual(layer.locate(.98, 1.5, .05)[2], "boundary_guard")

    def test_near_outer_boundary_quarantined(self):
        self.assertEqual(boundaries([feature()]).locate(.02, 1, .05)[2], "boundary_guard")

    def test_overlapping_states_ambiguous(self):
        self.assertEqual(boundaries([feature(), feature(iso="IN-B")]).locate(2, 2, .05)[2], "ambiguous_boundary")

    def test_open_ring_rejected(self):
        with self.assertRaises(ValueError):
            Ring(rectangle()[:-1])

    def test_non_geographic_crs_rejected(self):
        with self.assertRaises(ValueError):
            StateBoundaries({"type": "FeatureCollection", "crs": "EPSG:3857", "features": []})

    def test_multipolygon_island(self):
        obj = feature()
        obj['geometry'] = {'type': 'MultiPolygon', 'coordinates': [[rectangle()], [rectangle(10,10,12,12)]]}
        self.assertEqual(boundaries([obj]).locate(11, 11, .05)[0], 'IN-A')


def row(source="train", state="IN-UP", lat=28, lon=77, issue="", digest=""):
    return {"split": source, "state_iso": state, "state_name": state,
            "image_name": f"{lat:.4f}_{lon:.4f}.png", "candidate_lat": str(lat),
            "candidate_lon": str(lon), "location_issue": issue, "image_sha256": digest}


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.config = {"validation_state_iso": "IN-HR", "final_test_state_iso": "IN-BR",
                       "candidate_centre_exclusion_m": 2500, "excluded_image_sha256": ["constant"]}

    def test_no_audited_development_row_becomes_final_test(self):
        results = partition([row(state="IN-BR"), row(source="val", state="IN-BR"),
                             row(source="test", state="IN-BR", lat=26)], self.config)
        self.assertEqual([r['partition'] for r in results], ['quarantine', 'quarantine', 'test'])

    def test_original_test_outside_heldout_stays_reserved(self):
        result = partition([row(source="test", state="IN-UP")], self.config)[0]
        self.assertEqual(result['partition'], 'reserved_test')

    def test_multiple_validation_states(self):
        self.config['validation_state_isos'] = ['IN-HR', 'IN-GJ']
        results = partition([row(state='IN-HR'), row(state='IN-GJ', lon=72),
                             row(state='IN-UP', lon=80)], self.config)
        self.assertEqual([r['partition'] for r in results], ['val', 'val', 'train'])

    def test_neighbours_of_reserved_test_are_removed(self):
        results = partition([row(), row(source="test", state="IN-UP", lon=77.01)], self.config)
        self.assertEqual(results[0]['reason'], 'near_original_test_candidate_centre')

    def test_neighbours_of_validation_are_removed(self):
        results = partition([row(), row(state="IN-HR", lon=77.01)], self.config)
        self.assertEqual(results[0]['reason'], 'near_validation_candidate_centre')
        self.assertEqual(results[1]['partition'], 'val')

    def test_boundary_and_constant_images_excluded(self):
        results = partition([row(issue="boundary_guard"), row(lon=78, digest="constant")], self.config)
        self.assertEqual([r['partition'] for r in results], ['quarantine', 'quarantine'])

    def test_index_checks_true_distance(self):
        index = NeighbourIndex([row()])
        self.assertTrue(index.near(row(lon=77.02), 2500))
        self.assertFalse(index.near(row(lon=77.10), 2500))

    def test_same_validation_and_test_state_rejected(self):
        self.config['validation_state_iso'] = 'IN-BR'
        with self.assertRaises(ValueError):
            partition([], self.config)


class SplitPipelineTests(unittest.TestCase):
    def test_build_preserves_test_and_freezes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ('configs', 'artifacts/audit', 'data/train', 'data/val'):
                (root/folder).mkdir(parents=True)
            config = {'validation_state_iso': 'IN-HR', 'final_test_state_iso': 'IN-BR',
                      'candidate_centre_exclusion_m': 2500, 'boundary_guard_degrees': .05,
                      'minimum_partition_tiles': 1}
            (root/'configs/spatial_split.json').write_text(json.dumps(config))
            data = {'type': 'FeatureCollection', 'features': []}
            for iso, extent in [('IN-UP', (75,25,76,26)), ('IN-HR', (77,28,78,29)), ('IN-BR', (85,25,86,26))]:
                data['features'].append(feature([rectangle(*extent)], iso))
            boundary_path = root/'boundary.geojson'
            boundary_path.write_text(json.dumps(data))
            rows = [row(lat=25.5, lon=75.5), row(source='val', state='IN-HR', lat=28.5, lon=77.5),
                    row(source='test', state='IN-BR', lat=25.5, lon=85.5),
                    row(state='IN-BR', lat=25.6, lon=85.6)]
            for r in rows:
                for field in ('state_iso', 'state_name', 'location_issue'):
                    del r[field]
            with (root/'artifacts/audit/tile_inventory.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            sources = []
            for split in ('train', 'val'):
                selected = [r for r in rows if r['split'] == split]
                table = pa.Table.from_pylist([{'image_name': r['image_name'],
                                               'yolo_obb_label': ['1 0 0 1 0 1 1 0 1']} for r in selected])
                relative = f'data/{split}/{split}.parquet'
                pq.write_table(table, root/relative)
                sources.append({'path': relative})
            # No test parquet exists: generating splits must not require its content.
            sources.append({'path': 'data/test/test.parquet'})
            (root/'artifacts/dataset_manifest.json').write_text(json.dumps({'revision': 'fixture', 'files': sources}))
            report = build_splits(root, boundary_path)
            self.assertEqual(report['partition_counts'], {'train': 1, 'val': 1, 'test': 1, 'quarantine': 1})
            self.assertEqual(report['development_class_support']['train'], {'FCBK': 1})
            self.assertFalse(report['test_content_decoded'])
            self.assertFalse(report['training_ready'])
            with self.assertRaisesRegex(ValueError, 'already exists'):
                build_splits(root, boundary_path)


if __name__ == "__main__":
    unittest.main()
