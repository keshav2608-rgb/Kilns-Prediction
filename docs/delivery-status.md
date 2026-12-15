# Delivery audit — 2026-12-14

This document supersedes older phase progress statements. Code reaching a phase
does not establish that its experiments or deployment have been verified.

| Phase | Evidence | Outstanding acceptance criteria |
|---|---|---|
| 1 setup | Pinned laptop/GPU/app requirements, setup script | Clean container execution not verified locally |
| 2 audit | Actual Parquet audit, label plots, protected split manifest | Exact benchmark source transforms unavailable; explicitly excluded from mapped inference |
| 3 baseline | Saved notebook, baseline checkpoint hash and validation metrics | Completed image-space baseline; performance limits retained |
| 4 experiments | Native/upscaled diagnostic and negative augmentation result | Full input-size/model-size/imbalance/alternative comparisons not executed; augmentation checkpoint lost |
| 5 generalisation | State holdouts, hashes and centre guards, regional AP | Source-footprint separation cannot be proved; no geographic performance guarantee |
| 6 inference | GeoTIFF tiling, RGB conversion, masks, metric transforms, polygon NMS | New SCL-qualified real-scene run and manual geolocation validation needed |
| 7 screening | Configured references, metric Python/PostGIS backends, persistence | Real PostGIS execution, current legal consolidation and real receptor coverage remain unverified |
| 8 app | FastAPI/Leaflet, class/status/confidence/district filters and exports | Real attributed district boundary data absent; unknown districts retained |
| 9 delivery | Tests, container configuration, CI, README, report, frozen Bihar results | Container/PostGIS smoke run and remaining research acceptance criteria block full sign-off |

## Fixes implemented during this audit

- PostGIS is now an actual optional measurement/storage backend selected by
  `DATABASE_URL`; JSON rule snapshots and results are stored transactionally.
  SQL no longer duplicates distance thresholds. Docker starts the schema and
  seeds the default layer, and persists the database across restarts.
- The app container mounts checkpoint, demo and preview directories read-only,
  includes the SQL, waits for a healthy database, and binds the app to localhost.
  Weights are not redistributed in the image. A missing checkpoint is reported.
- GeoTIFF input requires projected metre coordinates, 10 m pixels, declared RGB
  order and SCL-QA provenance. Cloud/nodata-contaminated windows are skipped and
  counted. Raw uint16/float32 windows receive per-band minmax conversion to uint8;
  uint8 display imagery is retained. Release-linked preprocessing parity is
  unresolved. These checks are a pilot contract, not satellite product validation.
- New scene fetching uses local SCL classes 4/5/6, not a scene-wide cloud percentage
  as proof that a crop is clear. The old scene has no archived SCL and is labelled
  exploratory; its previous 42 candidates are not a validated inventory.
- Overpass partial/error payloads raise an error instead of becoming successful
  empty layers. New downloads preserve query provenance and relation geometry.
- Metric screening fails explicitly without GIS dependencies. It no longer uses
  the fallback whose geometry handling was insufficient for containment and overlap.
- Distances are compared before display rounding. Cross-class seam duplicates
  are suppressed by default. Polygon validity and coordinate checks reject bad inputs.
- Outside-Delhi data explicitly lacks state-specific assessment. Schools have no
  invented threshold; conditional Delhi and technology alerts remain manual-review
  prompts. An unknown geolocation uncertainty is reported as unknown, not zero.
- District assignment accepts an attributed boundary file through
  `DISTRICT_BOUNDARIES`; the UI/API filter unknown districts honestly. CSV and
  filtered GeoJSON exports are available. Uploaded text is escaped in popups.
- Bihar is correctly labelled evaluated in the UI. Final evaluation rejects an
  existing output and verifies the actual checkpoint rather than writing an
  assumed hash. No Bihar content was reopened during this work.

## Verification limits

The environment has no Docker/PostgreSQL executable, no CUDA GPU, and outbound
Python HTTPS connections are denied. WSL enumeration is also denied. There was
no approval request, infrastructure installation, external publication or
attempt to evade those restrictions. The missing augmentation checkpoint cannot
be recovered from the saved logs. Existing benchmark results are preserved.

`tests/test_postgis_integration.py` is a real-service test, explicitly skipped
without `TEST_DATABASE_URL`. `.github/workflows/verify.yml` defines the database
integration and Docker checks, but no workflow has been published or executed.
An unexecuted workflow is not passing evidence.

The remaining experiment runner is `scripts/run_experiment.py`. It requires the
pinned GPU environment and development archive; no experiment is fabricated or
reported as completed. Since Bihar results are already visible, any new model
comparison is exploratory. The existing final-test metrics describe only the
frozen baseline. A future selected model needs a newly reserved independent
evaluation, not repeated tuning against Bihar.

Full nine-phase sign-off is therefore **blocked**, despite the implemented
prototype and repaired delivery path. See `artifacts/delivery/verification.json`
for the latest locally observed verification rather than a percentage estimate.
