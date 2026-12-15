# Brick Kiln Compliance Monitor — Technical Report

Noncommercial GeoAI research and portfolio system for oriented brick kiln detection,
leakage-controlled geographic generalisation analysis, and official-rule siting
screening in Delhi NCT, India.

> Delivery review: [current acceptance status](delivery-status.md) supersedes older completion statements below. The original Bihar result is retained, but the nine-phase research/deployment acceptance criteria are not all satisfied.

## 1. Executive summary & scope

- **Target region (demo):** Delhi NCT (`IN-DL`), not automatically expanded to the wider NCR.
- **Legal disclaimer:** Every screening flag outputs **`potential violation, needs field verification`**.
  Satellite detections do not establish fuel (coal vs PNG/biomass), raw materials (fresh earth),
  permits, operating status, or establishment dates. Missing OpenStreetMap (OSM) receptors never
  establish compliance.
- **Novelty framing:** Detection + proximity/density screening and geographic generalisation
  benchmarks exist in prior literature (including *Scalable Methods for Brick Kiln Detection and
  Compliance Monitoring from Satellite Imagery*, `arxiv:2402.13796`, and `SentinelKilnDB`).
  This project contributes reproducible data auditing, leakage-guarded spatial splitting,
  controlled experimental verification, explicit georeferencing boundaries, and transparent
  compliance screening engineering.

## 2. Dataset audit & georeferencing boundaries

- **Dataset:** `SustainabilityLabIITGN/SentinelKilnDB`, immutable commit
  `48242579f58fbec5b40316f9eb03aac573676f2e` (3,742,834,436 bytes across `train.parquet`,
  `val.parquet`, and `test.parquet`).
- **Audit findings (`artifacts/audit/audit.json`):**
  - All 95,808 scanned development images (`71,856` train + `23,952` val) decode as `128×128` RGB PNGs.
  - Class imbalance across scanned development boxes:
    - Train (`63,787` boxes, `24,642` no-box tiles): `CFCBK 2,032`, `FCBK 34,292`, `Zigzag 27,463`.
    - Val (`21,042` boxes, `8,214` no-box tiles): `CFCBK 649`, `FCBK 11,339`, `Zigzag 9,054`.
  - Median box dimensions: `~4.85 × 9.94` pixels; many annotations are valid convex quadrilaterals
    fitted internally by Ultralytics to minimum-area rotated rectangles. Framework metrics are
    therefore fitted-rectangle AP, not original-quadrilateral AP.
  - One identical-image SHA256 group (`5c450eda...`) spanned 16 original train and 2 original val tiles.
  - Original published splits exhibited heavy spatial leakage: `70,534` `train–val`, `55,168`
    `test–train`, and `18,344` `test–val` candidate-centre pairs within `1,900 m`.
- **Georeferencing limitation (`docs/georeferencing-evidence.md`):**
  Released Parquet columns have no CRS, affine transform, timestamp, or source scene ID;
  filenames use 4-decimal rounded candidate centres (`lat_lon.png`). Benchmark tiles are
  therefore used strictly for image-space detection training/evaluation, whereas mapped
  inference (`src/kiln_monitor/inference.py`) requires explicit GeoTIFF CRS and affine metadata.

## 3. Leakage-controlled spatial splits (`split_v2`)

Using verified `geoBoundaries gbOpen / DataMeet` India ADM1 boundaries (2011, CC BY 2.5 India,
SHA256 `47aa0acb6f69868daee49143276f3ce323f18905ba7d38d0a86816b405028736`):
- **Train (`19,302` tiles, `1,627` no-box):** `IN-UP` (`11,033`), `IN-RJ` (`2,228`),
  `IN-WB` (`1,951`), `IN-PB` (`1,707`), `IN-AS` (`1,223`), `IN-JH` (`1,160`).
  Boxes: `CFCBK 1,338`, `FCBK 12,947`, `Zigzag 7,898`.
- **Validation (`2,719` tiles, `872` no-box):** `IN-GJ` (`1,597` tiles, `872` no-box) and
  `IN-HR` (`1,122` tiles, `0` no-box). Boxes: `CFCBK 43`, `FCBK 916`, `Zigzag 1,487`.
- **Final sealed test (`1,363` tiles):** `IN-BR` (original test split only; unopened during Phases 1–8).
- **Phase 5 verification (`artifacts/phase5/geo_eval_report.json`):** `0` shared train/val SHA256 hashes,
  `0` train tiles within `2,500 m` of val (minimum `12,414.97 m`), `0` development tiles within
  `2,500 m` of any original test centre (minimum `2,500.13 m` train, `2,500.02 m` val).

## 4. Detection baseline, tiny-object diagnosis & Phase 4 augmentation test

- **Tiny-object candidate-assignment diagnostic (16 training images, 23 boxes):**
  At `128 px`, `5/23` boxes had zero candidate centres in `RotatedTaskAlignedAssigner` (all 5 were
  FCBK). At `256 px` and `512 px`, `0/23` boxes had zero candidates. Overfit memorisation jumped
  from `mAP50 ≈ 0.842` (`128 px`) to `0.979` (`256 px`).
- **Phase 3 Baseline (`baseline_256_seed42`, YOLO11n-OBB, `imgsz=256`, AdamW `lr0=0.001`, no aug):**
  - Stopped at epoch 24 (best epoch 4), `0.869 h` on Tesla T4. Checkpoint SHA256:
    `4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81`.
  - **Pooled val:** Precision `0.52665`, Recall `0.62259`, mAP50 `0.54607`, **mAP50–95 `0.35942`**
    (`CFCBK 0.30064`, `FCBK 0.24901`, `Zigzag 0.52863`).
  - **Regional val:**
    - `IN-GJ` (`1,597` tiles, `872` neg): `mAP50 0.4219`, `mAP50–95 0.2639` (`FCBK AP50 0.6174`, `CFCBK 0.5622`, `Zigzag 0.0860` on 29 boxes).
    - `IN-HR` (`1,122` tiles, `0` neg): `mAP50 0.4685`, `mAP50–95 0.3269` (`Zigzag AP50 0.8823`, `FCBK 0.0547` on 101 boxes, `CFCBK` absent / `null`).
- **Phase 4 Experiment 1 (`augmentation_v1_seed42`, `fliplr=0.5, flipud=0.5, hsv_s=0.2, hsv_v=0.2`):**
  - Trained 46 epochs (`1.762 h`, best epoch 26). Aggregate val `mAP50–95` dropped to **`0.333`**
    (`-0.0264`), driven by FCBK (`0.2490 → 0.184`).
  - Steps 11–12 did not execute before Colab GPU quota exhausted. Remaining GPU ablations
    (`512 px`, `yolo11s-obb`, class imbalance, alternative detector, multi-seed) are deferred;
    **`baseline_256_seed42`** is retained as the active reference model.

## 5. End-to-end engineering pipeline (Phases 6–8)

- **Phase 6 (`src/kiln_monitor/inference.py`, `geo_export.py`):**
  `128×128` sliding-window tiling (preserving SentinelKilnDB ground scale with `stride=96` overlap),
  exact convex-quadrilateral Sutherland-Hodgman OBB polygon NMS across window seams, explicit
  `AffineTransform` / `rasterio` loading, and `EPSG:4326` GeoJSON export via `pyproj`.
- **Phase 7 (`configs/rules/delhi_nct_rules.json`, `receptors.py`, `screening.py`, `sql/postgis_screening.sql`):**
  - **DPCC / MPD-2021 notice:** Brick kilns (fresh earth + coal) listed on Delhi prohibited list;
    detections inside `IN-DL` research boundary trigger `potential violation, needs field verification`.
  - **MoEFCC G.S.R. 143(E) (2022-02-22):** `800 m` minimum buffer from habitation/fruit orchards;
    `1,000 m` minimum inter-kiln separation; non-Zigzag technology review (`FCBK`/`CFCBK`).
  - Measured in `EPSG:32643` (UTM Zone 43N via `pyproj` + `shapely`, with a hard error when required GIS dependencies are absent) plus full PostGIS DDL/view.
- **Phase 8 (`src/kiln_monitor/app.py`, `src/kiln_monitor/static/`):**
  FastAPI + Leaflet dark operations dashboard displaying the `IN-DL` research boundary, 800 m / 1,000 m
  inspection buffers, class/confidence filters, GeoJSON upload & live screening (`POST /api/screen`),
  and measured Phase 3–5 regional generalisation telemetry.

## 6. Sealed Bihar (`IN-BR`) final test evaluation & live Sentinel-2 screening

- **Final sealed Bihar test (`artifacts/final_test/bihar_test_metrics.json`, `1,363` tiles, CPU eval):**
  - Model: `baseline_256_seed42` (`4a0fa3f7...`), saved evaluation of the selected baseline. An independent pre-evaluation release manifest was not archived.
  - Aggregate fitted-rectangle metrics: Precision `0.5204`, Recall `0.5897`, mAP50 `0.5294`, **mAP50–95 `0.3956`**.
  - Per-class AP50 / AP50–95:
    - `Zigzag` (`1,035` boxes): `0.7387` / `0.5088`
    - `FCBK` (`444` boxes): `0.2641` / `0.1684`
    - `CFCBK` (`8` boxes, small support): `0.5854` / `0.5096`
  - Negative-tile check (`160` no-label tiles at `conf=0.25, iou=0.7`): `8 / 160` (`5.0%`) tiles received unmatched predictions (`6` FCBK, `3` Zigzag, `0` CFCBK).
- **Live Sentinel-2 L2A North Delhi / Sonipat NCR crop (`artifacts/live_demo/screened_detections.geojson`):**
  - Scene `S2C_43RFM_20261129_0_L2A` (`2026-11-29T05:41:06Z`, `EPSG:32643`, 2–98% stretch):
    `42` deduplicated detections (`40` FCBK, `1` Zigzag, `1` CFCBK), `14` inside `IN-DL` research boundary and `28` outside.
  - The saved Overpass-derived file contains `0` receptor features; no original query/response evidence was archived in the default crop (`receptor_count: 0`), reinforcing why missing OSM data never establishes compliance.
- **Verification & remaining optional item:**
  - `unittest` suite (current counts in `artifacts/delivery/verification.json`), `py_compile`, and live FastAPI + `EPSG:32643` Shapely screening all pass locally.
  - Containerised deployment (`docker compose up --build`) remains untested locally because Docker is not installed on `PATH`.

## 7. Licences & attributions

- **SentinelKilnDB:** Hugging Face card lists `CC BY-NC 4.0`; upstream GitHub README lists
  `CC BY-NC-SA 4.0` (discrepancy documented; noncommercial attribution retained).
- **Ultralytics YOLO11-OBB:** `AGPL-3.0` / commercial dual licence (DOTA OBB pretraining provenance).
- **OpenStreetMap:** `ODbL` (`© OpenStreetMap contributors`).
- **Boundaries:** `geoBoundaries gbOpen / DataMeet India` (`CC BY 2.5 India`, 2011 snapshot).


## Delivery hardening

PostGIS measurement and storage are implemented behind DATABASE_URL, with a rule-config snapshot per run. District filters retain unknown labels without supplied boundaries. GeoTIFF input now requires scale/band/QA provenance, skips cloud/nodata windows and records coverage. Cached scene candidates remain exploratory because their old radiometric stretch, cloud QA and receptor coverage are unverified. See delivery-status.md and rule-sources.md for remaining acceptance blockers.
