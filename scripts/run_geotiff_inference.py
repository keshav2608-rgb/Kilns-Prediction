"""Run tiled YOLO-OBB inference on a georeferenced GeoTIFF and export GeoJSON."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.geo_export import detections_to_geojson, write_geojson
from kiln_monitor.inference import (
    UltralyticsObbPredictor,
    load_geotiff_with_rasterio,
    run_tiled_inference,
)


def main():
    parser = argparse.ArgumentParser(description="Large-area GeoTIFF kiln detection -> GeoJSON")
    parser.add_argument("--geotiff", required=True, help="Input RGB GeoTIFF with CRS and affine")
    parser.add_argument("--weights", required=True, help="Path to trained YOLO-OBB weights (.pt)")
    parser.add_argument("--output", required=True, help="Output GeoJSON path")
    parser.add_argument("--expected-sha256", default=None, help="Optional weights SHA256 guard")
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--dedup-iou", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    image_rgb, affine = load_geotiff_with_rasterio(args.geotiff)
    predictor = UltralyticsObbPredictor(
        weights_path=args.weights,
        expected_sha256=args.expected_sha256,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    result = run_tiled_inference(
        image_rgb=image_rgb,
        affine=affine,
        predictor=predictor,
        tile_size=args.tile_size,
        stride=args.stride,
        dedup_iou=args.dedup_iou,
    )
    geojson = detections_to_geojson(
        result["deduplicated_detections"],
        model_id=Path(args.weights).stem,
        source_note=f"GeoTIFF affine ({Path(args.geotiff).name})",
    )
    out = write_geojson(geojson, args.output)
    print(
        f"Windows={result['windows']}, raw={result['raw_detections']}, "
        f"deduplicated={len(result['deduplicated_detections'])}, wrote={out}"
    )


if __name__ == "__main__":
    main()
