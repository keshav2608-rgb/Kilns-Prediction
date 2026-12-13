import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.download_data import verify_file


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sample.parquet"
        self.path.write_bytes(b"opaque download fixture")
        self.size = self.path.stat().st_size
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_valid_file(self):
        self.assertEqual(verify_file(self.path, self.size, self.digest), self.digest)

    def test_truncated_download_rejected(self):
        self.path.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Size mismatch"):
            verify_file(self.path, self.size, self.digest)

    def test_same_size_corruption_rejected(self):
        self.path.write_bytes(b"x" * self.size)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            verify_file(self.path, self.size, self.digest)

    def test_missing_download_rejected(self):
        with self.assertRaises(FileNotFoundError):
            verify_file(self.path.with_name("missing"), self.size, self.digest)


if __name__ == "__main__":
    unittest.main()
