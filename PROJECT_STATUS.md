# Project Status — Brick Kiln Compliance Monitor

Last updated: 2026-12-15 (Milestone 6 — All Core & UI Modules Implemented Local-Verified)

This file tracks module-by-module completion, current architecture, verified experiments, active blockers, and upcoming milestones against the project specification. Historical delivery audit details are also preserved in [docs/delivery-status.md](docs/delivery-status.md).

## Current Architecture

```text
Sentinel-2 L2A (STAC + SCL) ──► Remote Sensing Preprocessing (NDVI/NDBI/Composites/Affine Patches)
                                             │
SentinelKilnDB Audit & Spatial Split v2 ──► YOLO11n-OBB Detector (256px baseline; GPU/CPU)
                                             │
                                  Tiled Inference + Sutherland-Hodgman OBB NMS
                                             │
OSM Overpass Receptors + IN-DL Boundary ──► EPSG:32643 Metric / PostGIS Screening
                                             │
                                  FastAPI REST + Leaflet (-> React/TS/MapLibre in Milestone 6)
```

## Module & Deliverable Status

| Area | Status | Evidence / Key Files | Notes |
|---|---|---|---|
| **1. Data Acquisition & Preprocessing** | Implemented (Milestone 1) | `src/kiln_monitor/remote_sensing.py`, `scripts/fetch_delhi_scene.py`, `notebooks/03_remote_sensing_preprocessing.ipynb` | Added 10m/20m resampling, SCL cloud masking, True/False-Colour/SWIR composites, NDVI, NDBI, multi-date median compositing, clipping, and affine-preserving patch extraction. |
| **2. QGIS Integration** | Implemented (Milestone 1) | `scripts/build_qgis_project.py`, `docs/qgis-workflow.md` | Generates portable `.qgs` project linking IN-DL boundary, screened detections, receptors, and GeoTIFF. Desktop QGIS GUI not installed locally. |
| **3. Dataset Engineering** | Complete | `src/kiln_monitor/audit.py`, `src/kiln_monitor/spatial_split.py`, `artifacts/audit/`, `artifacts/spatial_v2/` | 95,808 dev tiles audited; `2,500 m` guard; Bihar (`IN-BR`, 1,363 tiles) isolated during Phases 1–8. |
| **4. Oriented Object Detection** | Baseline Done / GPU Ablations Ready | `notebooks/04_phase4_and_experiments_colab.ipynb`, `scripts/run_experiment.py` | `baseline_256_seed42` selected (`0.3594` val mAP50–95). `augmentation_v1` dropped to `0.333`. Connected Colab MCP runtime verified CPU-only (`cuda_available: False`); GPU ablations (`512px`, `yolo11s-obb`, imbalance, `yolov8n-obb`) & Exp B/C helpers ready in notebook/code. |
| **5. Model Evaluation & Generalisation** | Dev + Frozen Bihar + Threshold Sweep Done | `src/kiln_monitor/model_eval.py`, `artifacts/phase5/threshold_sweep_dev.json`, `artifacts/final_test/bihar_test_metrics.json` | Computed F1 & Rotated-IoU sweep across `2,719` dev tiles (`IN-GJ`+`IN-HR`): peak F1 `0.5599` at `conf=0.35` (mean Rotated IoU `0.7384`, neg-tile FP rate drops `10.89% -> 5.73%`). `IN-BR` frozen (`0.3956` mAP50–95). |
| **6. Geospatial Conversion** | Complete (GeoJSON + `.gpkg`) | `src/kiln_monitor/inference.py`, `src/kiln_monitor/geo_export.py` | Tiled windowing + exact convex polygon NMS + `AffineTransform` + OGC GeoPackage (`.gpkg`) WKB export & `/api/export?format=gpkg`. Localisation error sensitivity planned in Milestone 4. |
| **7. OSM & Reference GIS** | Expanded (Milestone 3) | `src/kiln_monitor/receptors.py`, `configs/delhi_nct_boundary_research.geojson` | Overpass queries cover residential `landuse`, `place`, `building=*`, `orchard`, `school`/`hospital`/`clinic`, and `highway=*` road `LineString`s; cached live demo still has `0` features without outbound rerun. |
| **8. Spatial Compliance Engine** | Complete (5-State + PostGIS Tables) | `src/kiln_monitor/screening.py`, `src/kiln_monitor/database.py`, `sql/postgis_screening.sql`, `configs/rules/delhi_nct_rules.json` | Added `nearest_sensitive_location`, `nearest_residential_building`, `nearest_road`, 5-state `assessment_state`, `osm_receptors` GiST table, and `kiln_verifications` persistence. |
| **9. Uncertainty & Reliability (Exp A + D)** | Implemented (Milestone 4) | `src/kiln_monitor/uncertainty.py`, `src/kiln_monitor/temporal.py`, `artifacts/experiments/experiment_a_uncertainty.json` | Separated confidence, positional sensitivity (±15 m band near 800 m / 1,000 m), OSM completeness, and applicability in `uncertainty_breakdown`. Added multi-date polygon change, spectral ΔNDVI/ΔNDBI, and encroachment analysis. |
| **10. FastAPI Backend & GPU Orchestrator** | Complete (Milestone 5) | `src/kiln_monitor/app.py`, `src/kiln_monitor/gpu_orchestrator.py`, `scripts/orchestrate_gpu.py` | Added Pydantic schemas, `/api/kilns/{id}`, `/api/kilns/{id}/receptors`, `PATCH /api/kilns/{id}/verify`, `PUT /api/rules`, `/api/report`, structured logging, plus autonomous Kaggle-first / Colab-fallback GPU runner with OOM batch-halving & `last.pt` resume. |
| **11. Frontend Dashboard** | Complete (React/TS/MapLibre) | `frontend/src/`, compiled into `src/kiln_monitor/static/` | React 18 + TypeScript + Tailwind CSS + MapLibre GL JS + Vite + Vitest (`App.test.tsx`). Includes 5-state/district/class/conf filters, receptor/road/school toggles, detail verification drawer, threshold sweep & regional charts, and GeoJSON/CSV/GPKG exports. |
| **12. Testing & Deployment** | Unit/UI Green / Docker Unrun Locally | `tests/` (85 Python tests), `frontend/src/App.test.tsx`, `Dockerfile`, `.github/workflows/verify.yml` | Local Python (84 pass, 1 skipped without PostGIS) + Vitest (1 pass) verified. Live `docker compose up`, `psql`, and remote GPU quota runs require external runtime services. |

## Dataset & Experiment Snapshot

- **SentinelKilnDB Revision:** `48242579f58fbec5b40316f9eb03aac573676f2e` (Parquet RGB 128x128 tiles; no released CRS/affine).
- **Selected Baseline (`baseline_256_seed42`):** SHA256 `4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81` — Pooled val mAP50-95 `0.3594`, Gujarat `0.2639`, Haryana `0.3269`, Frozen Bihar `0.3956`.
- **Cached Live Scene (`S2C_43RFM_20261129_0_L2A`):** Exploratory (42 candidates, 14 inside `IN-DL`, `receptor_count: 0`, lacks archived SCL mask).

## Key Technical Decisions & Unresolved Blockers

1. **Colab MCP:** `open_colab_browser_connection` + `run_code_cell` executed on live Colab (`Python 3.13.18`, `/content 107.62 GB free`), returning **`torch 2.14.1+cpu`, `cuda_available: False`, `nvidia-smi` absent**. GPU training runs in `04_phase4_and_experiments_colab.ipynb` wait on attaching a T4/GPU Colab or Kaggle runtime.
2. **Bihar Holdout Integrity:** Because `IN-BR` was evaluated on `baseline_256_seed42`, future Milestone 2 experiments report on dev (`IN-GJ` / `IN-HR`) or a fresh holdout and never re-tune against Bihar.
3. **Host Tooling Limits:** `node` and `npm` are installed; `docker`, `psql`, `qgis`, and local CUDA GPU are absent in this workstation environment.

## Next Milestones

- **Milestone 2:** Connect Colab GPU session via MCP; run Phase 4 comparisons (`input_512`, `model_small`, `imbalance_sampling`, `alternative_yolov8`), confidence/F1 sweeps, and Sentinel-2 multispectral Experiment C dataset setup.
- **Milestone 3:** GeoPackage (`.gpkg`) export, OSM building footprints + roads + school attribution, expanded PostGIS receptor schema + 5-state compliance rules.
- **Milestone 4:** Uncertainty-aware screening engine (Experiment A) & multi-date temporal monitoring (Experiment D).
- **Milestone 5:** FastAPI Pydantic schemas, detail/receptor/verification endpoints, rule management, structured logging.
- **Milestone 6:** React + TypeScript + Tailwind + MapLibre GL JS dashboard, frontend tests, final documentation & verification pass.
