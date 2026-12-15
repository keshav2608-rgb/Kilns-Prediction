"""Remote sensing acquisition & multispectral preprocessing utilities (Modules 1-2).

Supports Sentinel-2 L2A spectral band stacking, 20m -> 10m grid alignment,
Scene Classification Layer (SCL) cloud/shadow masking, spectral indices
(NDVI, NDBI), true/false-colour/SWIR composites, multi-date cloud-free median
compositing, AOI clipping, and sliding-window chip export with exact CRS and
affine preservation.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .inference import AffineTransform, generate_windows

SENTINEL2_SCL_CLASSES = {
    0: "No Data",
    1: "Saturated or defective",
    2: "Dark area pixels",
    3: "Cloud shadows",
    4: "Vegetation",
    5: "Not vegetated",
    6: "Water",
    7: "Unclassified",
    8: "Cloud medium probability",
    9: "Cloud high probability",
    10: "Thin cirrus",
    11: "Snow or ice",
}

DEFAULT_CLEAR_SCL_CLASSES = (4, 5, 6)


@dataclass(frozen=True)
class GeoreferencedPatch:
    """Image chip extracted from a larger raster with exact world transform."""

    patch_id: str
    window: tuple[int, int, int, int]
    data: np.ndarray
    affine: AffineTransform
    crs: str
    clear_fraction: float


def compute_scl_clear_mask(
    scl_array,
    clear_classes=DEFAULT_CLEAR_SCL_CLASSES,
    valid_data_mask=None,
):
    """Return boolean (H, W) mask where True denotes clear valid pixels."""
    scl = np.asarray(scl_array)
    if scl.ndim != 2:
        raise ValueError(f"Expected 2D SCL array, got shape {scl.shape}")
    clear = np.isin(scl, list(clear_classes))
    if valid_data_mask is not None:
        valid = np.asarray(valid_data_mask, dtype=bool)
        if valid.shape != scl.shape:
            raise ValueError(f"valid_data_mask shape {valid.shape} != SCL shape {scl.shape}")
        clear &= valid
    return clear


def normalized_difference(band_a, band_b, clear_mask=None):
    """Compute (band_a - band_b) / (band_a + band_b) safely as float32 with NaN guards."""
    a = np.asarray(band_a, dtype=np.float32)
    b = np.asarray(band_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Band shapes must match, got {a.shape} and {b.shape}")
    denom = a + b
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(denom) > 1e-6)
    if clear_mask is not None:
        mask = np.asarray(clear_mask, dtype=bool)
        if mask.shape != a.shape:
            raise ValueError(f"clear_mask shape {mask.shape} != band shape {a.shape}")
        valid &= mask
    out = np.full(a.shape, np.nan, dtype=np.float32)
    out[valid] = (a[valid] - b[valid]) / denom[valid]
    return out


def compute_ndvi(nir, red, clear_mask=None):
    """Normalized Difference Vegetation Index: (B08 - B04) / (B08 + B04)."""
    return normalized_difference(nir, red, clear_mask=clear_mask)


def compute_ndbi(swir1, nir, clear_mask=None):
    """Normalized Difference Built-up Index: (B11 - B08) / (B11 + B08)."""
    return normalized_difference(swir1, nir, clear_mask=clear_mask)


def _stretch_band_to_uint8(band, clear_mask=None, percentiles=(2.0, 98.0)):
    arr = np.asarray(band, dtype=np.float32)
    valid = np.isfinite(arr)
    if clear_mask is not None:
        valid &= np.asarray(clear_mask, dtype=bool)
    if not valid.any():
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr[valid], percentiles)
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    out = (scaled * 255.0).astype(np.uint8)
    if clear_mask is not None:
        out[~valid] = 0
    return out


def make_composite(band1, band2, band3, clear_mask=None, percentiles=(2.0, 98.0)):
    """Stack and contrast-stretch three 2D bands into an HxWx3 uint8 composite."""
    b1, b2, b3 = np.asarray(band1), np.asarray(band2), np.asarray(band3)
    if not (b1.shape == b2.shape == b3.shape) or b1.ndim != 2:
        raise ValueError("All three composite bands must be 2D arrays of identical shape")
    return np.stack(
        [
            _stretch_band_to_uint8(b1, clear_mask=clear_mask, percentiles=percentiles),
            _stretch_band_to_uint8(b2, clear_mask=clear_mask, percentiles=percentiles),
            _stretch_band_to_uint8(b3, clear_mask=clear_mask, percentiles=percentiles),
        ],
        axis=-1,
    )


def make_true_color_composite(red, green, blue, clear_mask=None, percentiles=(2.0, 98.0)):
    """True-colour RGB composite from Sentinel-2 B04, B03, B02."""
    return make_composite(red, green, blue, clear_mask=clear_mask, percentiles=percentiles)


def make_false_color_composite(nir, red, green, clear_mask=None, percentiles=(2.0, 98.0)):
    """False-colour vegetation/urban composite from Sentinel-2 B08, B04, B03."""
    return make_composite(nir, red, green, clear_mask=clear_mask, percentiles=percentiles)


def make_swir_composite(swir2, swir1, red, clear_mask=None, percentiles=(2.0, 98.0)):
    """Shortwave-infrared composite (B12, B11, B04) highlighting bare clay and baked surfaces."""
    return make_composite(swir2, swir1, red, clear_mask=clear_mask, percentiles=percentiles)


def cloud_free_median_composite(scenes, clear_masks):
    """Build a per-pixel median composite across multi-date (C, H, W) scenes.

    Cloud/shadow/nodata pixels excluded by each scene's clear mask are replaced
    with NaN prior to temporal median aggregation.
    """
    if not scenes:
        raise ValueError("At least one scene is required for temporal compositing")
    if len(scenes) != len(clear_masks):
        raise ValueError("scenes and clear_masks must have the same length")
    first = np.asarray(scenes[0], dtype=np.float32)
    if first.ndim != 3:
        raise ValueError(f"Expected (C, H, W) scene arrays, got shape {first.shape}")
    masked_stack = []
    for scene, mask in zip(scenes, clear_masks):
        arr = np.asarray(scene, dtype=np.float32).copy()
        clr = np.asarray(mask, dtype=bool)
        if arr.shape != first.shape:
            raise ValueError(f"Scene shape mismatch: {arr.shape} != {first.shape}")
        if clr.shape != first.shape[1:]:
            raise ValueError(f"Mask shape mismatch: {clr.shape} != {first.shape[1:]}")
        arr[:, ~clr] = np.nan
        masked_stack.append(arr)
    stacked = np.stack(masked_stack, axis=0)  # (T, C, H, W)
    # Compute nanmedian safely without RuntimeWarning on all-NaN pixels.
    valid_any = np.isfinite(stacked).any(axis=0)
    out = np.full(first.shape, np.nan, dtype=np.float32)
    for band_idx in range(first.shape[0]):
        band_valid = valid_any[band_idx]
        if band_valid.any():
            out[band_idx, band_valid] = np.nanmedian(
                stacked[:, band_idx, band_valid], axis=0
            )
    return out


def align_band_to_grid(
    src_array,
    src_transform,
    src_crs,
    dst_shape,
    dst_transform,
    dst_crs,
    resampling="bilinear",
):
    """Reproject/resample a 2D band array to match an exact target raster grid."""
    import rasterio.enums
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    src = np.asarray(src_array)
    if src.ndim != 2:
        raise ValueError(f"Expected 2D source band, got shape {src.shape}")
    resampling_map = {
        "nearest": rasterio.enums.Resampling.nearest,
        "bilinear": rasterio.enums.Resampling.bilinear,
        "cubic": rasterio.enums.Resampling.cubic,
    }
    if resampling not in resampling_map:
        raise ValueError(f"Unsupported resampling mode '{resampling}'")
    s_tr = (
        src_transform
        if isinstance(src_transform, Affine)
        else Affine(
            src_transform.a, src_transform.b, src_transform.c,
            src_transform.d, src_transform.e, src_transform.f,
        )
    )
    d_tr = (
        dst_transform
        if isinstance(dst_transform, Affine)
        else Affine(
            dst_transform.a, dst_transform.b, dst_transform.c,
            dst_transform.d, dst_transform.e, dst_transform.f,
        )
    )
    dst = np.zeros(dst_shape, dtype=src.dtype)
    reproject(
        source=src,
        destination=dst,
        src_transform=s_tr,
        src_crs=src_crs,
        dst_transform=d_tr,
        dst_crs=dst_crs,
        resampling=resampling_map[resampling],
    )
    return dst


def read_multispectral_geotiff(path):
    """Read a multispectral GeoTIFF preserving data (C, H, W), AffineTransform, CRS, and band names."""
    import rasterio

    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"GeoTIFF has no CRS metadata: {path}")
        data = src.read()
        t = src.transform
        affine = AffineTransform(t.a, t.b, t.c, t.d, t.e, t.f, crs=src.crs.to_string())
        descriptions = tuple(
            desc or f"band_{idx + 1}" for idx, desc in enumerate(src.descriptions)
        )
        return {
            "data": data,
            "affine": affine,
            "crs": src.crs.to_string(),
            "descriptions": descriptions,
            "tags": dict(src.tags()),
            "nodata": src.nodata,
        }


def clip_raster_to_bounds(raster_chw, transform, crs, bounds):
    """Clip a (C, H, W) raster to (left, bottom, right, top) in the raster's own CRS."""
    from rasterio.transform import Affine
    from rasterio.windows import Window, from_bounds, transform as window_transform

    arr = np.asarray(raster_chw)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got shape {arr.shape}")
    left, bottom, right, top = bounds
    if left >= right or bottom >= top:
        raise ValueError("Clip bounds must satisfy left < right and bottom < top")
    r_tr = (
        transform
        if isinstance(transform, Affine)
        else Affine(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f)
    )
    win = from_bounds(left, bottom, right, top, r_tr).round_offsets().round_lengths()
    _, height, width = arr.shape
    col_off = max(0, int(win.col_off))
    row_off = max(0, int(win.row_off))
    col_end = min(width, col_off + int(win.width))
    row_end = min(height, row_off + int(win.height))
    if col_end <= col_off or row_end <= row_off:
        raise ValueError("Requested clip bounds do not intersect the raster")
    clipped_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
    w_tr = window_transform(clipped_win, r_tr)
    cropped = arr[:, row_off:row_end, col_off:col_end]
    return cropped, AffineTransform(w_tr.a, w_tr.b, w_tr.c, w_tr.d, w_tr.e, w_tr.f, crs=crs)


def extract_georeferenced_patches(
    raster_chw,
    transform,
    crs,
    tile_size=128,
    stride=96,
    clear_mask=None,
    min_clear_fraction=0.0,
):
    """Slice a (C, H, W) raster into patches while keeping exact shifted AffineTransform."""
    arr = np.asarray(raster_chw)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) raster, got shape {arr.shape}")
    if not (0.0 <= min_clear_fraction <= 1.0):
        raise ValueError("min_clear_fraction must lie in [0, 1]")
    _, height, width = arr.shape
    if clear_mask is not None:
        mask = np.asarray(clear_mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(f"clear_mask shape {mask.shape} != raster spatial shape {(height, width)}")
    else:
        mask = None

    windows = generate_windows(width, height, tile_size=tile_size, stride=stride)
    patches = []
    for idx, (x0, y0, x1, y1) in enumerate(windows):
        if mask is not None:
            clear_fraction = float(mask[y0:y1, x0:x1].mean())
            if clear_fraction < min_clear_fraction:
                continue
        else:
            clear_fraction = 1.0
        origin_x, origin_y = transform.pixel_to_world(x0, y0)
        patch_affine = AffineTransform(
            a=transform.a,
            b=transform.b,
            c=origin_x,
            d=transform.d,
            e=transform.e,
            f=origin_y,
            crs=crs,
        )
        patches.append(
            GeoreferencedPatch(
                patch_id=f"patch_{idx:04d}_{x0}_{y0}",
                window=(x0, y0, x1, y1),
                data=arr[:, y0:y1, x0:x1],
                affine=patch_affine,
                crs=crs,
                clear_fraction=clear_fraction,
            )
        )
    return patches


def write_geotiff(path, data_chw, affine, crs, descriptions=None, tags=None, nodata=None):
    """Write a (C, H, W) array to GeoTIFF with explicit CRS, affine, and tags."""
    import rasterio
    from rasterio.transform import Affine

    arr = np.asarray(data_chw)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got shape {arr.shape}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r_tr = (
        affine
        if isinstance(affine, Affine)
        else Affine(affine.a, affine.b, affine.c, affine.d, affine.e, affine.f)
    )
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype=arr.dtype,
        crs=crs,
        transform=r_tr,
        nodata=nodata,
    ) as dst:
        dst.write(arr)
        if descriptions:
            for band_idx, desc in enumerate(descriptions, start=1):
                dst.set_band_description(band_idx, desc)
        if tags:
            dst.update_tags(**tags)
    return out_path
