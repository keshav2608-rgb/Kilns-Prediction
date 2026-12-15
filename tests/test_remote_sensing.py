import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin, xy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_qgis_project import build_qgis_project  # noqa: E402
from kiln_monitor.remote_sensing import (  # noqa: E402
    align_band_to_grid,
    clip_raster_to_bounds,
    cloud_free_median_composite,
    compute_ndbi,
    compute_ndvi,
    compute_scl_clear_mask,
    extract_georeferenced_patches,
    make_false_color_composite,
    make_swir_composite,
    make_true_color_composite,
    read_multispectral_geotiff,
    write_geotiff,
)


class RemoteSensingTests(unittest.TestCase):
    def test_scl_mask_and_spectral_indices(self):
        scl = np.array([[4, 5], [8, 3]], dtype=np.uint8)
        clear = compute_scl_clear_mask(scl)
        expected_clear = np.array([[True, True], [False, False]])
        np.testing.assert_array_equal(clear, expected_clear)

        nir = np.array([[0.6, 0.2], [0.5, 0.0]], dtype=np.float32)
        red = np.array([[0.2, 0.2], [0.5, 0.0]], dtype=np.float32)
        swir1 = np.array([[0.4, 0.6], [0.5, 0.0]], dtype=np.float32)

        ndvi = compute_ndvi(nir, red, clear_mask=clear)
        ndbi = compute_ndbi(swir1, nir, clear_mask=clear)

        self.assertAlmostEqual(float(ndvi[0, 0]), (0.6 - 0.2) / (0.6 + 0.2), places=5)
        self.assertAlmostEqual(float(ndvi[0, 1]), 0.0, places=5)
        self.assertTrue(np.isnan(ndvi[1, 0]))
        self.assertTrue(np.isnan(ndvi[1, 1]))
        self.assertAlmostEqual(float(ndbi[0, 0]), (0.4 - 0.6) / (0.4 + 0.6), places=5)
        self.assertAlmostEqual(float(ndbi[0, 1]), (0.6 - 0.2) / (0.6 + 0.2), places=5)

    def test_composites_and_cloud_free_median(self):
        rng = np.random.default_rng(7)
        b02 = rng.uniform(100, 1000, size=(32, 32)).astype(np.float32)
        b03 = rng.uniform(100, 1000, size=(32, 32)).astype(np.float32)
        b04 = rng.uniform(100, 1000, size=(32, 32)).astype(np.float32)
        b08 = rng.uniform(500, 2000, size=(32, 32)).astype(np.float32)
        b11 = rng.uniform(300, 1500, size=(32, 32)).astype(np.float32)
        b12 = rng.uniform(200, 1400, size=(32, 32)).astype(np.float32)
        clear = np.ones((32, 32), dtype=bool)
        clear[0:4, 0:4] = False

        rgb = make_true_color_composite(b04, b03, b02, clear_mask=clear)
        fcc = make_false_color_composite(b08, b04, b03, clear_mask=clear)
        swir = make_swir_composite(b12, b11, b04, clear_mask=clear)
        for comp in (rgb, fcc, swir):
            self.assertEqual(comp.shape, (32, 32, 3))
            self.assertEqual(comp.dtype, np.uint8)
            self.assertEqual(int(comp[0:4, 0:4].sum()), 0)

        # Temporal median replaces cloudy pixels from date 1 using clear pixels from date 2.
        s1 = np.full((2, 4, 4), 100.0, dtype=np.float32)
        s1[:, 0, 0] = 9999.0  # cloud spike masked out
        m1 = np.ones((4, 4), dtype=bool)
        m1[0, 0] = False

        s2 = np.full((2, 4, 4), 200.0, dtype=np.float32)
        m2 = np.ones((4, 4), dtype=bool)

        med = cloud_free_median_composite([s1, s2], [m1, m2])
        self.assertAlmostEqual(float(med[0, 0, 0]), 200.0, places=5)
        self.assertAlmostEqual(float(med[0, 1, 1]), 150.0, places=5)

    def test_align_clip_and_patch_affine_preservation(self):
        # 20m coarse band covering 4x4 pixels (80m x 80m) resampled onto 10m 8x8 target grid.
        src_tr = from_origin(700000.0, 3200000.0, 20.0, 20.0)
        dst_tr = from_origin(700000.0, 3200000.0, 10.0, 10.0)
        coarse = np.arange(16, dtype=np.float32).reshape(4, 4)
        aligned = align_band_to_grid(
            coarse, src_tr, "EPSG:32643", (8, 8), dst_tr, "EPSG:32643", resampling="nearest"
        )
        self.assertEqual(aligned.shape, (8, 8))
        self.assertAlmostEqual(float(aligned[0, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(aligned[7, 7]), 15.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "multi.tif"
            cube = np.stack([aligned, aligned + 10.0, aligned + 20.0], axis=0)
            write_geotiff(
                tif,
                cube,
                dst_tr,
                "EPSG:32643",
                descriptions=("B04", "B08", "B11"),
                tags={"SENSOR": "Sentinel-2"},
            )
            loaded = read_multispectral_geotiff(tif)
            self.assertEqual(loaded["crs"], "EPSG:32643")
            self.assertEqual(loaded["descriptions"], ("B04", "B08", "B11"))

            # Clip upper-left 40m x 40m box -> 4x4 pixels at 10m
            cropped, crop_tr = clip_raster_to_bounds(
                loaded["data"], loaded["affine"], loaded["crs"], (700010.0, 3199950.0, 700050.0, 3199990.0)
            )
            self.assertEqual(cropped.shape, (3, 4, 4))
            self.assertAlmostEqual(crop_tr.c, 700010.0, places=6)
            self.assertAlmostEqual(crop_tr.f, 3199990.0, places=6)

            patches = extract_georeferenced_patches(
                loaded["data"], loaded["affine"], loaded["crs"], tile_size=4, stride=4
            )
            self.assertEqual(len(patches), 4)
            # Check pixel center equivalence for last patch (origin x0=4, y0=4 -> +40m, -40m)
            last = patches[-1]
            wx, wy = last.affine.pixel_to_world(0.5, 0.5)
            rx, ry = xy(dst_tr, 4, 4, offset="center")
            self.assertAlmostEqual(wx, rx, places=6)
            self.assertAlmostEqual(wy, ry, places=6)

    def test_qgis_project_generation(self):
        import xml.etree.ElementTree as ET

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test_project.qgs"
            build_qgis_project(output_path=out)
            root = ET.parse(out).getroot()
            self.assertEqual(root.tag, "qgis")
            crs = root.find("./projectCrs/spatialrefsys/authid").text
            self.assertEqual(crs, "EPSG:32643")
            layer_names = [el.text for el in root.findall("./projectlayers/maplayer/layername")]
            self.assertEqual(len(layer_names), 5)


if __name__ == "__main__":
    unittest.main()
