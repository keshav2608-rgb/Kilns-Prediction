# Brick Kiln Compliance Monitor

Noncommercial GeoAI research prototype for oriented brick-kiln detection and
spatial inspection screening around Delhi. Python, YOLO11n-OBB, Rasterio,
PostGIS, FastAPI, React, TypeScript, Tailwind CSS and MapLibre GL JS.

**Status: working prototype; full nine-phase verification is blocked.**
See [delivery acceptance status](docs/delivery-status.md) for implemented work,
unrun experiments and infrastructure/data limits. No completion percentage is claimed.

Every alert states **potential violation, needs field verification**. Detections
cannot establish fuel, permits, emissions, operation status or establishment date.
Missing OSM data never establishes compliance.

## Evidence and measured results

SentinelKilnDB is pinned to revision
`48242579f58fbec5b40316f9eb03aac573676f2e`. Its Parquet records contain binary
128 x 128 RGB PNGs and DOTA/YOLO annotations. Source quadrilaterals are preserved;
Ultralytics fits minimum-area rectangles, so the following are fitted-rectangle AP.

- Audited 71,856 train and 23,952 validation records, including negatives,
  box sizes, malformed labels and identical image hashes.
- Established a development split with 19,302 training and 2,719 validation tiles.
  Held-out validation states are Gujarat and Haryana. The Bihar evaluation
  contains 1,363 original-test tiles.
- Applied a 2,500 m candidate-centre guard. Rounded centres and missing source
  transforms mean this is not proof of exact footprint non-overlap.
- Native-size memorisation diagnostics found five boxes with no assigner
  candidate centres at 128 px and zero at 256 px. Upscaling adds no observed detail.
- Selected the baseline before the recorded Bihar evaluation. Its checkpoint
  SHA256 is `4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81`.

| Evaluation | Precision | Recall | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| Baseline pooled validation | 0.5267 | 0.6226 | 0.5461 | 0.3594 |
| Augmentation validation (rounded saved log) | 0.558 | 0.569 | 0.531 | 0.333 |
| Frozen baseline Bihar test | 0.5204 | 0.5897 | 0.5294 | 0.3956 |

Bihar per-class AP50 / AP50-95: CFCBK **0.5854 / 0.5096** (8 boxes),
FCBK **0.2641 / 0.1684** (444), Zigzag **0.7387 / 0.5088** (1,035).
Eight of 160 no-label tiles received predictions at confidence 0.25 and NMS IoU
0.7. These are unmatched predictions relative to annotations, not field-verified errors.
CPU framework inference averaged 8.77 ms/image; this excludes complete pipeline latency.

Regional results differ sharply. Haryana FCBK AP50 is 0.0547 and Zigzag AP50 is
0.8823; Gujarat FCBK AP50 is 0.6174 and Zigzag AP50 is 0.0860. Class supports,
negative-image prevalence and scene backgrounds differ, so pooled AP is insufficient.

Augmentation degraded the primary metric. Shadow changes and colour cues are
possible explanations, not established causes: the recipe changed multiple
transforms together. Its checkpoint was not recovered after GPU quota expired;
only saved training logs support the aggregate result. Full size, imbalance and
alternative-detector comparisons remain unrun. See [experiment review](docs/phase-4-experiments.md).

Bihar has already been evaluated. New development runs are exploratory and must
not use it for model selection or claim another fresh final test.

## Pipeline and scope

```mermaid
flowchart LR
 A[SentinelKilnDB audit] --> B[Spatial development splits]
 B --> C[Baseline and development evaluation]
 D[GeoTIFF with CRS, RGB and cloud QA] --> E[Tiled detection and polygon deduplication]
 C --> E
 E --> F[GeoJSON candidates]
 G[OSM receptor proxies and configured references] --> H[Metric screening]
 F --> H
 H --> I[PostGIS evidence storage or local Shapely]
 I --> J[FastAPI and Leaflet inspection map]
```

Benchmark filenames do not provide verified transforms. Benchmark imagery is
used in image space; mapped inference requires explicit GeoTIFF georeferencing.
No exact benchmark polygons have been invented.

The cached November 2026 scene straddles Delhi and Sonipat. It contains 42 model
candidates, 14 inside the research Delhi boundary. It is **exploratory**: local
cloud QA was not archived and the receptor file is empty without query provenance.
Its candidate count is not a validated kiln inventory or a completed habitation
screening result. The app labels these limits directly. Outside Delhi it provides
national proximity indicators only; Haryana-specific applicability is unassessed.

Rule references, dates, unknown effective dates and caveats are versioned in
[the rules config](configs/rules/delhi_nct_rules.json) and [source review](docs/rule-sources.md).
No universal school-distance threshold is invented. Technology and conditional
Delhi-list entries prompt manual review, not legal determinations.

## Local setup and verification

Use Python 3.13 and PowerShell. Training belongs in the pinned Colab/Kaggle
Python GPU environment, not a Julia kernel or a local CPU-only session.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-laptop.lock.txt -r requirements-app.in
.\.venv\Scripts\python.exe scripts/verify_delivery.py
.\.venv\Scripts\python.exe scripts/run_server.py
```

Open `http://127.0.0.1:8000`. The UI includes a map, class/status/confidence/district
filters, validation overlays, filtered GeoJSON export and GeoTIFF/GeoJSON upload.
Without local model/demo artifacts it shows an explicitly synthetic fixture.
Place the privately retained selected checkpoint at
`artifacts/models/baseline_256_seed42_best.pt`; inference verifies its hash.
Raw data and weights are not bundled or automatically redistributed.

For real district assignment, set `DISTRICT_BOUNDARIES` to an EPSG:4326
FeatureCollection with `metadata.source_url` and a `properties.district` field
on each polygon. No district boundary dataset is currently bundled. Missing or
ambiguous assignments remain unknown. Supplied administrative data needs its
own provenance and licence review.

### GeoTIFF contract

The pilot accepts north-up projected metre coordinates with 10 m pixels, verified
RGB band order (`RGB_ORDER=red,green,blue`) and local SCL QA
(`CLOUD_QA=scl_masked_clear`). These tags must describe actual preparation;
adding tags to unverified imagery does not establish validity. Cloud/nodata
windows are skipped and counted. Raw uint16/float32 windows receive per-band
minmax conversion; prepared uint8 display RGB is preserved. Exact parity with
the benchmark preprocessing remains unverified.

```powershell
.\.venv\Scripts\python.exe scripts/fetch_delhi_scene.py
```

This requires working outbound access to STAC, COGs and Overpass. The script uses
SCL clear classes and saves the product/date, RGB and mask provenance. Crop-wide
cloud-free conditions are not inferred from scene-level cloud percentage.

### PostGIS and Docker

```powershell
docker compose up --build
```

Compose persists PostGIS, waits for readiness and mounts local model/demo/preview
directories read-only. The app initializes its schema and seeds the map layer.
`DATABASE_URL` selects real PostGIS measurements and transactional storage of
rules, receptors and results. Without it, local screening uses Shapely in
EPSG:32643. There is no silent approximation fallback.

Docker/PostGIS execution has **not** been verified in this workspace. The supplied
CI workflow defines real database and container checks; it has not been run.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Model/demo readiness and configured backend |
| `GET /api/rules` | Dated screening reference config |
| `GET /api/metrics` | Development and existing frozen final-test metrics |
| `GET /api/kilns` | Filter by district, kiln_type, flagged, min_confidence |
| `GET /api/districts` | Available district labels, including unknown |
| `GET /api/alerts` | Flagged candidates |
| `GET /api/export?format=geojson` | Filtered GeoJSON, CSV or OGC GeoPackage (`format=gpkg`) |
| `GET /api/kilns/{kiln_id}` | Single kiln feature + uncertainty axes + review status |
| `GET /api/kilns/{kiln_id}/receptors` | Nearest OSM receptors sorted by metric EPSG:32643 distance |
| `PATCH /api/kilns/{kiln_id}/verify` | Record `Human verified` / `Human rejected` / `Pending review` |
| `PUT /api/rules` | Update editable distance threshold with validation & disclaimers |
| `GET /api/report` | Consolidated class/5-state metrics, sweep & Experiment A summary |
| `POST /api/screen` | Screen a detection FeatureCollection with optional receptors |
| `POST /api/infer-geotiff` | Infer and screen a prepared GeoTIFF; 64 MiB upload limit |

## Research and licences

- [Technical report](docs/technical-report.md), [data audit](docs/data-audit.md),
  [georeferencing evidence](docs/georeferencing-evidence.md), and
  [generalisation report](docs/phase-5-generalisation.md).
- [Third-party notices](NOTICE.md): SentinelKilnDB has an unresolved
  CC BY-NC versus CC BY-NC-SA discrepancy. Ultralytics has AGPL/commercial terms;
  noncommercial use does not remove AGPL obligations. DOTA pretrained-weight
  provenance, OSM ODbL and administrative-boundary attribution also apply.
- Detection, policy screening and geographic generalisation have prior work.
  This is a reproduction/engineering contribution, not a claim to invent them.
- No public release, deployment, maintainer contact or external message was made.
