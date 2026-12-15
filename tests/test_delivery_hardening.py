"""Regression checks for the delivery audit's concrete failure cases."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from kiln_monitor.app import create_app
from kiln_monitor.inference import load_geotiff_with_rasterio, run_tiled_inference, AffineTransform
from kiln_monitor.receptors import overpass_elements_to_geojson
from kiln_monitor.rules import load_rules
from kiln_monitor.screening import _make_metric_distance_fn


class DeliveryHardeningTests(unittest.TestCase):
    def test_overpass_partial_response_is_not_successful_empty_data(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            overpass_elements_to_geojson({'elements': [], 'remark': 'runtime error: timeout'})

    def test_relation_hole_is_not_filled_or_replaced_by_centroid(self):
        def member(role, corners):
            return {'role': role, 'geometry': [{'lon': x, 'lat': y} for x, y in corners]}
        result = overpass_elements_to_geojson({'elements': [{'type': 'relation', 'id': 1,
            'tags': {'landuse': 'residential'}, 'members': [
                member('outer', [(77,28),(77.1,28),(77.1,28.1),(77,28.1),(77,28)]),
                member('inner', [(77.02,28.02),(77.04,28.02),(77.04,28.04),(77.02,28.04),(77.02,28.02)])]}]})
        self.assertEqual(len(result['features'][0]['geometry']['coordinates']), 2)

    def test_metric_backend_handles_containment_and_intersection(self):
        distance, _ = _make_metric_distance_fn('EPSG:32643')
        polygon = {'type':'Polygon','coordinates': [[[77,28],[77.1,28],[77.1,28.1],[77,28.1],[77,28]]]}
        self.assertEqual(distance(polygon, {'type':'Point','coordinates':[77.05,28.05]}), 0)

    def test_raster_rejects_wrong_scale_and_missing_qa(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'input.tif'
            def write(resolution, tags=None):
                with rasterio.open(target, 'w', driver='GTiff', width=128, height=128,
                    count=3, dtype='uint16', crs='EPSG:32643', transform=from_origin(700000,3200000,resolution,resolution)) as dst:
                    dst.write(np.ones((3,128,128),dtype=np.uint16))
                    if tags: dst.update_tags(**tags)
            write(20)
            with self.assertRaisesRegex(ValueError, '10-metre'):
                load_geotiff_with_rasterio(target)
            write(10, {'RGB_ORDER':'red,green,blue'})
            with self.assertRaisesRegex(ValueError, 'CLOUD_QA'):
                load_geotiff_with_rasterio(target)
            write(10, {'RGB_ORDER':'red,green,blue','CLOUD_QA':'scl_masked_clear'})
            image, affine = load_geotiff_with_rasterio(target)
            self.assertEqual(image.shape,(128,128,3))

    def test_cloud_windows_skipped_and_reflectance_normalized(self):
        seen=[]
        image=np.ma.array(np.arange(128*200*3,dtype=np.uint16).reshape(128,200,3),mask=False)
        image.mask[0,0,:]=True
        def predictor(patch):
            seen.append(patch)
            return []
        result=run_tiled_inference(image,AffineTransform(10,0,700000,0,-10,3200000,'EPSG:32643'),predictor)
        self.assertEqual(result['skipped_windows_cloud_or_nodata'],1)
        self.assertEqual(seen[0].dtype,np.uint8)
        self.assertEqual(int(seen[0].min()),0)
        self.assertEqual(int(seen[0].max()),255)

    def test_rules_have_explicit_dated_provenance(self):
        for rule in load_rules()['rules']:
            self.assertTrue(rule['source_url'].startswith('https://'))
            self.assertIn('checked_on',rule)
            self.assertIn('effective_from',rule)

    def test_filters_exports_and_malformed_input(self):
        from fastapi.testclient import TestClient
        with patch.dict(os.environ, {}, clear=True):
            client=TestClient(create_app())
            self.assertEqual(client.post('/api/screen',json={'detections':[]}).status_code,400)
            self.assertEqual(client.get('/api/kilns?min_confidence=2').status_code,422)
            self.assertEqual(client.get('/api/kilns?district=does-not-exist').json()['features'],[])
            self.assertEqual(client.get('/api/export?format=csv').status_code,200)
            self.assertIn('kiln_id',client.get('/api/export?format=csv').text)
            self.assertEqual(client.get('/api/export?format=exe').status_code,400)
            self.assertEqual(client.get('/api/alerts').status_code,200)
            self.assertEqual(client.post('/api/infer-geotiff',content=b'not a TIFF').status_code,400)

    def test_sampling_is_repeatable_and_keeps_epoch_image_count(self):
        from scripts.run_experiment import sampling_list
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            images=root/'images'; labels=root/'labels'
            images.mkdir(); labels.mkdir()
            for i in range(8):
                (images/f'{i}.png').write_bytes(b'not decoded by sampler')
                (labels/f'{i}.txt').write_text('0 0 0 1 0 1 1 0 1' if i==0 else '')
            sampling_list(images,labels,root/'a.txt',42)
            sampling_list(images,labels,root/'b.txt',42)
            self.assertEqual((root/'a.txt').read_text(),(root/'b.txt').read_text())
            self.assertEqual(len((root/'a.txt').read_text().splitlines()),8)

    def test_final_test_guard_does_not_reopen_protected_data(self):
        from scripts.run_final_test import evaluate_bihar_test
        with tempfile.TemporaryDirectory() as directory:
            report=Path(directory)/'existing.json'
            report.write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'already exists'):
                evaluate_bihar_test('missing_manifest','missing_test','missing_weights',report)

    def test_small_raster_is_padded_without_reporting_padding_detections(self):
        seen=[]
        def predictor(patch):
            seen.append(patch.shape)
            return [{'pixel_corners':[(100,100),(110,100),(110,110),(100,110)],
                     'class_id':1,'confidence':0.9}]
        result=run_tiled_inference(np.zeros((64,64,3),dtype=np.uint8),
            AffineTransform(10,0,700000,0,-10,3200000,'EPSG:32643'),predictor)
        self.assertEqual(seen,[(128,128,3)])
        self.assertEqual(result['raw_detections'],0)


if __name__ == '__main__':
    unittest.main()
