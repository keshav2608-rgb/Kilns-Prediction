r"""Fetch a real low-cloud Sentinel-2 L2A GeoTIFF crop + OSM receptors near Delhi NCT / NCR border,
run baseline_256_seed42 tiled inference, and save screened GeoJSON for the live dashboard.

Run in user PowerShell (requires outbound network access):
    .\.venv\Scripts\python.exe scripts\fetch_delhi_scene.py
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from rasterio.warp import reproject
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.geo_export import detections_to_geojson, write_geojson
from kiln_monitor.inference import AffineTransform, UltralyticsObbPredictor, run_tiled_inference
from kiln_monitor.receptors import fetch_osm_receptors
from kiln_monitor.screening import screen_detections

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
EXPECTED_SHA256 = "4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81"


def _stretch_uint8(band):
    lo, hi = np.percentile(band, (2, 98))
    if hi <= lo:
        return np.zeros_like(band, dtype=np.uint8)
    scaled = np.clip((band.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Fetch real Sentinel-2 GeoTIFF crop & run live kiln screening")
    # Default bbox straddles North Delhi NCT / Sonipat NCR border (approx 11 km x 11 km)
    parser.add_argument("--west", type=float, default=77.02)
    parser.add_argument("--south", type=float, default=28.80)
    parser.add_argument("--east", type=float, default=77.14)
    parser.add_argument("--north", type=float, default=28.91)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out-dir", default="artifacts/live_demo")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Searching AWS Earth Search Sentinel-2 L2A STAC...")
    search_payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [args.west, args.south, args.east, args.north],
        "datetime": "2025-01-01T00:00:00Z/2026-12-01T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 10}},
        "limit": 5,
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
    }
    resp = requests.post(STAC_SEARCH_URL, json=search_payload, timeout=45)
    resp.raise_for_status()
    items = resp.json().get("features", [])
    if not items:
        raise RuntimeError("No low-cloud Sentinel-2 L2A scene found for bounding box")

    item = items[0]
    print(f"Selected scene {item['id']} ({item['properties'].get('datetime')})")
    assets = item["assets"]
    band_urls = [assets["red"]["href"], assets["green"]["href"], assets["blue"]["href"]]

    arrays = []
    out_transform = None
    out_crs = None
    for idx, url in enumerate(band_urls):
        with rasterio.open(url) as src:
            if out_crs is None:
                out_crs = src.crs
            tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            left, bottom = tr.transform(args.west, args.south)
            right, top = tr.transform(args.east, args.north)
            win = from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
            if out_transform is None:
                out_transform = src.window_transform(win)
            if src.crs != out_crs or src.window_transform(win) != out_transform:
                raise ValueError('RGB assets are not aligned to the same crop grid')
            band = src.read(1, window=win, boundless=True, fill_value=0)
            arrays.append(band)

    rgb = np.stack(arrays, axis=-1)
    # Product-level cloud percentages do not describe this crop. Use local SCL.
    if 'scl' not in assets:
        raise RuntimeError('Scene lacks SCL cloud QA; refusing unqualified inference')
    with rasterio.open(assets['scl']['href']) as qa:
        scl = np.zeros(rgb.shape[:2], dtype='uint8')
        reproject(source=rasterio.band(qa, 1), destination=scl,
            dst_transform=out_transform, dst_crs=out_crs, resampling=Resampling.nearest)
    clear = np.isin(scl, [4, 5, 6]) & (rgb > 0).all(axis=2)
    if not clear.any():
        raise RuntimeError('Crop has no clear valid SCL pixels')
    tif_path = out_dir / "delhi_ncr_s2_rgb.tif"
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=rgb.shape[0],
        width=rgb.shape[1],
        count=3,
        dtype=rgb.dtype,
        crs=out_crs,
        transform=out_transform,
    ) as dst:
        dst.write(rgb.transpose(2, 0, 1))
        dst.write_mask(clear.astype('uint8') * 255)
        dst.update_tags(RGB_ORDER='red,green,blue', CLOUD_QA='scl_masked_clear',
            PREPROCESSING='per-window per-band minmax to uint8; no added spatial detail',
            SCENE_ID=item['id'], OBSERVED_AT=item['properties'].get('datetime', 'unknown'))
    print(f"Saved real GeoTIFF ({rgb.shape[1]}x{rgb.shape[0]} px, {out_crs}) -> {tif_path}")

    print("Fetching OSM receptors via Overpass...")
    receptors = fetch_osm_receptors(args.south, args.west, args.north, args.east)
    rec_path = out_dir / "delhi_ncr_receptors.geojson"
    write_geojson(receptors, rec_path)
    print(f"Saved {len(receptors['features'])} OSM receptors -> {rec_path}")

    weights_path = ROOT / "artifacts" / "models" / "baseline_256_seed42_best.pt"
    predictor = UltralyticsObbPredictor(
        weights_path=weights_path,
        expected_sha256=EXPECTED_SHA256,
        imgsz=256,
        conf=args.conf,
        iou=0.7,
        device="cpu",
    )
    affine = AffineTransform(
        out_transform.a,
        out_transform.b,
        out_transform.c,
        out_transform.d,
        out_transform.e,
        out_transform.f,
        crs=out_crs.to_string(),
    )
    masked_rgb = np.ma.array(rgb, mask=np.broadcast_to(~clear[:, :, None], rgb.shape))
    inf = run_tiled_inference(masked_rgb, affine, predictor, tile_size=128, stride=96, dedup_iou=0.5)
    det_gj = detections_to_geojson(
        inf["deduplicated_detections"],
        model_id="baseline_256_seed42",
        source_note=f"Sentinel-2 L2A {item['id']} ({out_crs.to_string()}, per-window minmax, SCL QA)",
    )
    screened = screen_detections(det_gj, receptors_geojson=receptors)
    screened["metadata"]["scene_id"] = item["id"]
    screened["metadata"]["scene_datetime"] = item["properties"].get("datetime")
    screened["metadata"]["is_synthetic_fixture"] = False
    screened['metadata']['skipped_windows_cloud_or_nodata'] = inf['skipped_windows_cloud_or_nodata']
    screened['metadata']['preprocessing_validation'] = 'Not independently validated against release-linked source GeoTIFFs'
    out_gj = out_dir / "screened_detections.geojson"
    write_geojson(screened, out_gj)
    print(
        f"Screened {len(screened['features'])} real detections "
        f"(flagged={screened['metadata']['flagged_potential_violations']}) -> {out_gj}"
    )


if __name__ == "__main__":
    main()
