import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

from scripts.prepare_spatial_data import download_boundary, validate_boundary


class BoundaryDownloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/"boundary.geojson"
        self.payload = json.dumps({"type": "FeatureCollection", "features": [{}]*36}).encode()
        self.config = {"boundary_url": "https://example.test/primary",
                       "boundary_fallback_urls": ["https://example.test/mirror"],
                       "boundary_expected_bytes": len(self.payload),
                       "boundary_expected_sha256": hashlib.sha256(self.payload).hexdigest()}

    def test_403_falls_back_and_checks_content(self):
        forbidden = urllib.error.HTTPError(self.config["boundary_url"], 403, "Forbidden", {}, None)
        with mock.patch('scripts.prepare_spatial_data.urllib.request.urlopen',
                        side_effect=[forbidden, io.BytesIO(self.payload)]) as request:
            url = download_boundary(self.config, self.path)
        self.assertEqual(url, self.config["boundary_fallback_urls"][0])
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertIn('BrickKilnComplianceMonitor', request.call_args[0][0].get_header('User-agent'))

    def test_wrong_content_never_promoted(self):
        with mock.patch('scripts.prepare_spatial_data.urllib.request.urlopen',
                        side_effect=lambda *a, **k: io.BytesIO(b'x'*len(self.payload))):
            with self.assertRaisesRegex(RuntimeError, 'No verified boundary'):
                download_boundary(self.config, self.path)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.path.with_suffix('.part').exists())

    def test_lfs_pointer_rejected(self):
        self.path.write_bytes(b'version https://git-lfs.github.com/spec/v1\noid sha256:example\n')
        with self.assertRaisesRegex(ValueError, 'LFS pointer'):
            validate_boundary(self.path, self.config)

    def test_wrong_feature_count_rejected_even_with_matching_hash(self):
        payload = b'{"type":"FeatureCollection","features":[]}'
        self.path.write_bytes(payload)
        self.config.update(boundary_expected_bytes=len(payload),
                           boundary_expected_sha256=hashlib.sha256(payload).hexdigest())
        with self.assertRaisesRegex(ValueError, '36 GeoJSON'):
            validate_boundary(self.path, self.config)
