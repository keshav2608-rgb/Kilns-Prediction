"""Large-area tiled OBB inference and cross-window polygon deduplication.

Never reconstruct transforms from rounded filenames; callers must supply
explicit raster affine transforms and CRS metadata.
"""

from dataclasses import dataclass, field
import hashlib
from pathlib import Path

from .audit import CLASSES


@dataclass(frozen=True)
class AffineTransform:
    """2D affine transform mapping (col, row) pixel corners to (x, y) CRS coordinates.

    Matches GDAL/Rasterio convention:
        x = c + a * col + b * row
        y = f + d * col + e * row
    """

    a: float
    b: float
    c: float
    d: float
    e: float
    f: float
    crs: str

    def pixel_to_world(self, col, row):
        return (self.c + self.a * col + self.b * row, self.f + self.d * col + self.e * row)


@dataclass
class Detection:
    """Single oriented bounding-box detection in both raster pixel and source CRS space."""

    class_id: int
    class_name: str
    confidence: float
    pixel_corners: list[tuple[float, float]]
    world_corners: list[tuple[float, float]]
    crs: str
    tile_origin: tuple[int, int] = (0, 0)
    metadata: dict = field(default_factory=dict)


def polygon_area(points):
    """Shoelace area of a 2D polygon."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


def _ensure_ccw(points):
    signed = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        signed += x1 * y2 - x2 * y1
    return list(points) if signed >= 0 else list(reversed(points))


def _clip_polygon_against_edge(subject, edge_start, edge_end):
    """Clip subject polygon against the left half-plane of directed edge (edge_start -> edge_end)."""
    ex1, ey1 = edge_start
    ex2, ey2 = edge_end

    def inside(p):
        return (ex2 - ex1) * (p[1] - ey1) - (ey2 - ey1) * (p[0] - ex1) >= -1e-12

    def intersect(p1, p2):
        dx_e, dy_e = ex2 - ex1, ey2 - ey1
        dx_s, dy_s = p2[0] - p1[0], p2[1] - p1[1]
        denom = dx_e * dy_s - dy_e * dx_s
        if abs(denom) < 1e-15:
            return p2
        t = ((p1[0] - ex1) * dy_s - (p1[1] - ey1) * dx_s) / denom
        # Line-line intersection parameter along p1->p2
        u = ((ex1 - p1[0]) * dy_e - (ey1 - p1[1]) * dx_e) / (-denom)
        u = max(0.0, min(1.0, u))
        return (p1[0] + u * dx_s, p1[1] + u * dy_s)

    output = []
    if not subject:
        return output
    prev = subject[-1]
    prev_in = inside(prev)
    for curr in subject:
        curr_in = inside(curr)
        if curr_in:
            if not prev_in:
                output.append(intersect(prev, curr))
            output.append(curr)
        elif prev_in:
            output.append(intersect(prev, curr))
        prev, prev_in = curr, curr_in
    return output


def convex_polygon_intersection_area(poly_a, poly_b):
    """Exact intersection area of two 2D convex polygons via Sutherland-Hodgman."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0
    clipped = _ensure_ccw(poly_a)
    clipper = _ensure_ccw(poly_b)
    for edge_start, edge_end in zip(clipper, clipper[1:] + clipper[:1]):
        clipped = _clip_polygon_against_edge(clipped, edge_start, edge_end)
        if not clipped:
            return 0.0
    return polygon_area(clipped)


def polygon_iou(poly_a, poly_b):
    """IoU of two 2D convex quadrilaterals/polygons."""
    area_a = polygon_area(poly_a)
    area_b = polygon_area(poly_b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter = convex_polygon_intersection_area(poly_a, poly_b)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def generate_windows(width, height, tile_size=128, stride=96):
    """Generate (x0, y0, x1, y1) pixel windows covering an image with trailing edge alignment."""
    if width <= 0 or height <= 0 or tile_size <= 0 or stride <= 0:
        raise ValueError("Image dimensions, tile_size, and stride must be positive")
    if stride > tile_size:
        raise ValueError("stride must not exceed tile_size; gaps would be left uncovered")

    def _axis_starts(limit):
        if limit <= tile_size:
            return [0]
        starts = list(range(0, limit - tile_size + 1, stride))
        if starts[-1] != limit - tile_size:
            starts.append(limit - tile_size)
        return starts

    xs = _axis_starts(width)
    ys = _axis_starts(height)
    return [(x, y, min(x + tile_size, width), min(y + tile_size, height)) for y in ys for x in xs]


def deduplicate_detections(detections, iou_threshold=0.5, class_agnostic=False):
    """Greedy OBB polygon NMS across overlapping sliding windows."""
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("iou_threshold must be in [0, 1]")
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept = []
    for candidate in ordered:
        suppressed = False
        for existing in kept:
            if not class_agnostic and candidate.class_id != existing.class_id:
                continue
            if polygon_iou(candidate.pixel_corners, existing.pixel_corners) >= iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return kept


class UltralyticsObbPredictor:
    """CPU/GPU Ultralytics YOLO-OBB wrapper preserving 128px->256px training scale."""

    def __init__(self, weights_path, expected_sha256=None, imgsz=256, conf=0.25, iou=0.7, device="cpu"):
        weights = Path(weights_path)
        if not weights.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {weights}")
        if expected_sha256 is not None:
            digest = hashlib.sha256(weights.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"Checkpoint SHA256 mismatch: {digest} != {expected_sha256}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed in this environment. "
                "Install requirements-app.in in PowerShell before running model inference."
            ) from exc
        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device

    def __call__(self, tile_rgb):
        # Ultralytics treats numpy ndarray inputs as OpenCV BGR and converts BGR->RGB
        # internally; convert RGB->BGR here so band order matches PIL/PNG training.
        source = tile_rgb[:, :, ::-1].copy() if hasattr(tile_rgb, "ndim") and tile_rgb.ndim == 3 else tile_rgb
        results = self.model.predict(
            source=source,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        parsed = []
        for res in results:
            if res.obb is None or len(res.obb) == 0:
                continue
            polys = res.obb.xyxyxyxy.detach().cpu().tolist()
            confs = res.obb.conf.detach().cpu().tolist()
            clss = res.obb.cls.detach().cpu().tolist()
            for poly, conf_val, cls_val in zip(polys, confs, clss):
                cls_id = int(cls_val)
                parsed.append(
                    {
                        "class_id": cls_id,
                        "class_name": CLASSES.get(cls_id, str(cls_id)),
                        "confidence": float(conf_val),
                        "pixel_corners": [(float(x), float(y)) for x, y in poly],
                    }
                )
        return parsed


def load_geotiff_with_rasterio(path, max_pixels=16_000_000):
    """Load an RGB GeoTIFF and its explicit affine transform + CRS via rasterio."""
    try:
        import rasterio
    except ImportError as exc:
        raise RuntimeError(
            "rasterio is not installed in this environment. "
            "Install requirements-app.in in PowerShell to read GeoTIFF rasters."
        ) from exc

    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"GeoTIFF has no CRS metadata: {path}")
        if src.count < 3:
            raise ValueError(f"Expected at least 3 bands (RGB), got {src.count}: {path}")
        if src.width * src.height > max_pixels:
            raise ValueError("Raster exceeds the pilot memory limit; split it into smaller GeoTIFFs")
        if not src.crs.is_projected or any(abs(v - 10.0) > 0.1 for v in src.res):
            raise ValueError("Expected projected 10-metre pixels; reproject/resample before inference")
        if any(axis.unit_name.lower() not in ('metre', 'meter') for axis in __import__('pyproj').CRS(src.crs).axis_info):
            raise ValueError("Raster CRS axes must use metres")
        if len(set(src.dtypes[:3])) != 1 or src.dtypes[0] not in ('uint8', 'uint16', 'float32'):
            raise ValueError("Expected RGB uint8 display or uint16/float32 surface reflectance")
        if src.transform.b != 0 or src.transform.d != 0:
            raise ValueError("Expected north-up imagery; reproject rotated rasters first")
        if not src.tags().get('RGB_ORDER') == 'red,green,blue':
            raise ValueError("GeoTIFF must declare RGB_ORDER=red,green,blue after band-order verification")
        if src.tags().get('CLOUD_QA') != 'scl_masked_clear':
            raise ValueError("GeoTIFF must declare CLOUD_QA=scl_masked_clear after scene-classification QA")
        bands = src.read([1, 2, 3])
        # Convert (C, H, W) -> (H, W, C)
        image_rgb = bands.transpose(1, 2, 0)
        import numpy as np
        invalid = (src.read_masks([1, 2, 3]) != 255).any(axis=0) | ~np.isfinite(image_rgb).all(axis=2)
        image_rgb = np.ma.array(image_rgb, mask=np.broadcast_to(invalid[:, :, None], image_rgb.shape))
        t = src.transform
        affine = AffineTransform(t.a, t.b, t.c, t.d, t.e, t.f, crs=src.crs.to_string())
        return image_rgb, affine


def run_tiled_inference(
    image_rgb,
    affine,
    predictor,
    tile_size=128,
    stride=96,
    dedup_iou=0.5,
    class_agnostic=True,
):
    """Run sliding-window inference over a georeferenced RGB array and deduplicate OBBs."""
    height, width = image_rgb.shape[:2]
    if not 0 < dedup_iou <= 1:
        raise ValueError("dedup_iou must lie in (0, 1]")
    windows = generate_windows(width, height, tile_size=tile_size, stride=stride)
    raw_detections = []
    skipped_windows = 0

    for x0, y0, x1, y1 in windows:
        patch = image_rgb[y0:y1, x0:x1]
        if hasattr(patch, 'dtype'):
            import numpy as np
            if np.ma.isMaskedArray(patch) and np.ma.getmaskarray(patch).any():
                skipped_windows += 1
                continue
            patch = np.asarray(patch)
            if patch.dtype != np.uint8:
                lo = patch.min(axis=(0, 1)).astype(np.float32)
                hi = patch.max(axis=(0, 1)).astype(np.float32)
                patch = ((patch.astype(np.float32) - lo) / np.maximum(hi - lo, 1) * 255).clip(0, 255).astype(np.uint8)
            valid_height, valid_width = patch.shape[:2]
            if valid_height < tile_size or valid_width < tile_size:
                patch = np.pad(patch, ((0, tile_size-valid_height), (0, tile_size-valid_width), (0,0)))
        for pred in predictor(patch):
            if hasattr(patch, 'dtype') and any(
                x < 0 or y < 0 or x > x1-x0 or y > y1-y0 for x, y in pred['pixel_corners']
            ):
                continue
            full_pixels = [(px + x0, py + y0) for px, py in pred["pixel_corners"]]
            world_corners = [affine.pixel_to_world(px, py) for px, py in full_pixels]
            cls_id = int(pred["class_id"])
            raw_detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=pred.get("class_name") or CLASSES.get(cls_id, str(cls_id)),
                    confidence=float(pred["confidence"]),
                    pixel_corners=full_pixels,
                    world_corners=world_corners,
                    crs=affine.crs,
                    tile_origin=(x0, y0),
                )
            )

    kept = deduplicate_detections(
        raw_detections, iou_threshold=dedup_iou, class_agnostic=class_agnostic
    )
    return {
        "windows": len(windows),
        "skipped_windows_cloud_or_nodata": skipped_windows,
        "raw_detections": len(raw_detections),
        "deduplicated_detections": kept,
    }
