# Georeferencing evidence and release gate

Checked on 2026-12-13. Dataset revision:
`48242579f58fbec5b40316f9eb03aac573676f2e`.

## Observed in the downloaded release

The actual five-column Parquet schema contains image names, binary image bytes,
and three lists of annotation strings. No column provides a source scene/tile ID,
CRS, affine transform, acquisition date or footprint. Inspected PNGs have no Pillow
metadata. Filename pattern observed in all split names is latitude_longitude.png.
The decimal values therefore provide candidate locations, not verified tile transforms.

## Evidence in current author code

The inspected patch script reads a source affine, creates overlapping patches,
stretches each RGB channel independently, and rounds calculated centres to four
decimal places for filenames. It does not explicitly convert source-CRS outputs
to longitude/latitude there. Its lower-right metadata calculation needs a pixel
extent check. Labels are normalised using separately constructed patch polygons.

These observations explain what must be validated; they do not prove the exact
script version or parameters that produced this immutable dataset release.
The current download script also uses a date interval different from the card.
Do not infer acquisition dates from either without release-specific scene metadata.

Sources inspected, mutable `main` (not tied to the dataset release):

- [Patch extraction and label processing](https://github.com/rishabh-mondal/SENTINELKILNDB_NeurIPS_2025/blob/main/data_scripts/tile_processing.py)
- [Imagery acquisition](https://github.com/rishabh-mondal/SENTINELKILNDB_NeurIPS_2025/blob/main/data_scripts/sentinel_tile_bulk_download.py)
- [Annotation conversion](https://github.com/rishabh-mondal/SENTINELKILNDB_NeurIPS_2025/blob/main/data_scripts/label_format_coversion.py)

## Why we cannot reconstruct exact tile transforms yet

1. Four-decimal-degree rounding loses position precision. At Delhi's latitude,
   half a rounding unit is roughly 5.6 m north/south and 4.9 m east/west. This
   describes rounding alone, not total positional accuracy.
2. A nominal 10 m resolution does not establish the output raster CRS or affine.
3. The inspected metadata corner calculation uses lower-right offsets with indices
   already advanced by a patch width/height. Verify whether that extends the
   metadata one pixel beyond the actual extraction window; do not silently fix it.
4. No release-linked patch metadata or GeoTIFFs are present among downloaded files.

## Required next evidence

- Release-linked patch metadata with original source tile IDs and footprints,
  plus original CRS/affine/window indices or original GeoTIFFs.
- Confirmation of band scaling, dates, pixel conventions and edge handling.
- A documented administrative boundary dataset and boundary version.
- Overlay checks against trusted georeferenced imagery, with measured residuals.

Contacting maintainers is one possible next step, but no message has been sent.
If metadata cannot be recovered, training on the released image-space labels
may remain useful; mapped inference must use newly acquired GeoTIFFs with
preserved transforms and a separately validated preprocessing pipeline.
Spatial holdouts still require conservative boundary buffers and location checks.

## Current permitted outputs

- Image-space OBB overlays and label/data quality statistics.
- Approximate centre-point coverage and candidate neighbour tables, clearly labelled.
- No authoritative kiln polygons, legal distance measurements, state assignments,
  or final geographic training split claims.
