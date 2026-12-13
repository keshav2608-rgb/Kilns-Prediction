# Spatial split decision and remaining execution step

The user delegated implementation decisions with "DO WHAT IS BEST". Continue
resolving the current data-phase blockers without asking them to choose methods.
Do not treat that as permission to claim unverified results or send external messages.

## Chosen design

- Demo remains Delhi NCT. Do not relabel it NCR or infer that it contains suitable kilns.
- Provisional validation state: Haryana (`IN-HR`).
- Provisional final-test state: Bihar (`IN-BR`), using only its original published
  test rows. All development rows assigned to Bihar are quarantined, since they
  have already been included in the broad data audit.
- Other original test records stay reserved. None become training or validation.
- Other eligible Indian states supply training tiles. Foreign and unassigned
  candidate locations are excluded from this India-specific experiment.
- These choices precede any model results. The actual state coverage and class
  support must be inspected before approving a run; small partitions cause failure.

## Boundary source

Use full-detail geoBoundaries gbOpen India ADM1, content-pinned to SHA256
`47aa0acb6f69868daee49143276f3ce323f18905ba7d38d0a86816b405028736`
and 46,170,854 bytes, as published in the official repository's Git LFS pointer.
The provider metadata names DataMeet India community, CC BY 2.5 India, 36 units,
and boundary year 2011. A recent build date does not prove contemporary surveyed
boundaries. This is a research partition layer, not legal evidence.

Source inspected 2026-12-13:
[provider metadata](https://www.geoboundaries.org/api/current/gbOpen/IND/ADM1/).
The exact download URLs and licence are stored in `configs/spatial_split.json`.
The website snapshot URL returned HTTP 403 in the user's terminal. The downloader
now tries the official GitHub media endpoint, the repository's raw-download link,
then the website snapshot, accepting only the same expected hash and byte count.
The content pin protects reproducibility even though GitHub URLs include `main`:
new content is rejected rather than silently substituted. The old website snapshot
is not assumed byte-identical; it is accepted only if its checksum also matches.
Subsequent local changes are rejected. HTML error pages and Git LFS pointer files
are never accepted as data. Actual successful source URL is recorded in provenance.

Checksum source inspected 2026-12-13:
[official LFS pointer](https://raw.githubusercontent.com/wmgeolab/geoBoundaries/main/releaseData/gbOpen/IND/ADM1/geoBoundaries-IND-ADM1.geojson).
Live payload downloading remains unverified in the restricted agent session.

## Conservative candidate-location controls

Exclude locations whose surrounding +/-0.05 degree box intersects a boundary
segment bounding box. This deliberately over-excludes ambiguous border tiles;
it is a degree-based exclusion heuristic, not a legal distance measurement.

Quarantine development tiles within 2,500 m spherical distance of *any* original
test candidate centre, then quarantine training tiles within that distance of
selected validation centres. The radius adds margin over the nominal diagonal
of a 128 x 128 tile at 10 m/pixel. It is not proof of nonoverlap when source
transforms are unknown, and is not a siting threshold.

An executed metadata-only check on the real inventory found:

| Original development split | Within test-centre guard | Outside guard |
| --- | ---: | ---: |
| Train | 39,176 | 32,680 |
| Validation | 13,074 | 10,878 |

These are preliminary candidate-centre counts before state filtering and border
exclusions. They are not final partition sizes. This substantial data loss is
preferable to reporting potentially inflated independence claims.

Exclude the audited constant-image SHA256 group from development partitions.
Preserve source images and labels. Record every excluded tile's reason.

## Implementation and tests

`scripts/prepare_spatial_data.py` downloads the versioned full-detail boundary
file (roughly 44 MB), assigns candidate centres to Polygon/MultiPolygon features,
handles holes and ambiguous intersections, applies the guards and writes:

- `artifacts/spatial/split_manifest.csv`
- `artifacts/spatial/split_report.json`

Development class support is computed by reading only the name and OBB columns
of original train/validation files. No test-label or test-image content is read.
The report captures input, boundary and split hashes and leaves `training_ready`
false until reviewed. A second split-generation run refuses to overwrite the
existing manifest. Preserve it in a separate checkout if redesign is necessary.

33 tests pass, including synthetic full-pipeline execution, test protection,
boundary holes/islands, border exclusion, reserved-test neighbour exclusion,
HTTP 403 fallback and rejection of corrupt, pointer or malformed boundary files.
The real boundary download and state assignment have not run in this session:
outbound socket access is blocked (`WinError 10013`). No new package is needed.

Run from your own PowerShell in the project directory:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_spatial_data.py
```

The real report may expose insufficient rare-class support or unexpected boundary
attributes. Stop and inspect that evidence; do not silently change states based on
test results. Test class support is intentionally not calculated yet.

## Georeferencing decision

Do not reconstruct benchmark kiln polygons from rounded filenames. Keep exact
benchmark georeferencing unresolved unless release-linked metadata can be recovered.
For the eventual mapped demo, acquire fresh surface-reflectance GeoTIFFs, preserve
their CRS/affine and scene metadata, and validate RGB preprocessing separately.
That implementation belongs to inference; it is not a reason to claim exact
benchmark locations now. No maintainer has been contacted.

## Geometry-conversion decision

For a future YOLO OBB baseline, preserve source quadrilaterals and explicitly
measure the conversion to minimum-area rectangles. Do not silently replace source
labels or discard nonrectangular convex boxes. Benchmark conversion behaviour
against the pinned detector implementation before selecting the training format.
