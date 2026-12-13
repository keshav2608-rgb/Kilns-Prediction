# Brick Kiln Compliance Monitor — Delhi NCT GeoAI Screener

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![YOLOv11-OBB](https://img.shields.io/badge/Detector-YOLO11n--OBB-0F172A)
![FastAPI](https://img.shields.io/badge/Web%20App-FastAPI%20%2B%20Leaflet-009688?logo=fastapi&logoColor=white)
![Spatial](https://img.shields.io/badge/Spatial%20CRS-EPSG%3A32643%20%2F%20PostGIS-336791?logo=postgresql&logoColor=white)
![Tests](https://img.shields.io/badge/Offline%20Tests-59%20passing-22C55E)

**An end-to-end GeoAI engineering system that detects brick kilns from satellite imagery, measures spatial compliance against verified Indian environmental siting norms, and serves an interactive inspection map.**

> **Mandatory Screening Notice**
> Every flagged kiln in this system reads strictly: **`potential violation, needs field verification`**.
> Satellite imagery cannot determine fuel type (coal vs. PNG/biomass), raw materials (fresh earth), operating permits/Consent to Operate (CTO), active status, or establishment date. Likewise, missing OpenStreetMap (OSM) features never prove compliance.

---

## Table of Contents

- [Brick Kiln Compliance Monitor — Delhi NCT GeoAI Screener](#brick-kiln-compliance-monitor--delhi-nct-geoai-screener)
  - [Table of Contents](#table-of-contents)
  - [1. What This Project Does](#1-what-this-project-does)
  - [2. Brick Kiln Types \& Why Orientation Matters](#2-brick-kiln-types--why-orientation-matters)
  - [3. System Architecture](#3-system-architecture)
  - [4. Technical Deep Dive (Phases 1–9)](#4-technical-deep-dive-phases-19)
    - [Phase 1–2: Dataset Audit, Georeferencing Limits \& Leakage-Free Spatial Split](#phase-12-dataset-audit-georeferencing-limits--leakage-free-spatial-split)
    - [Phase 3: Tiny-Object Diagnosis \& Baseline Detector](#phase-3-tiny-object-diagnosis--baseline-detector)
    - [Phase 4: Controlled Augmentation Experiment](#phase-4-controlled-augmentation-experiment)
    - [Phase 5: Geographic Generalisation \& Domain Shift](#phase-5-geographic-generalisation--domain-shift)
    - [Phase 6: Large-Area GeoTIFF Inference \& Oriented Polygon NMS](#phase-6-large-area-geotiff-inference--oriented-polygon-nms)
    - [Phase 7: Verified Siting Rules, OSM Receptors \& Metric / PostGIS Screening](#phase-7-verified-siting-rules-osm-receptors--metric--postgis-screening)
    - [Phase 8: FastAPI Backend \& Interactive Map Console](#phase-8-fastapi-backend--interactive-map-console)
    - [Phase 9: Sealed Final Test (Bihar) \& Live Sentinel-2 Screening](#phase-9-sealed-final-test-bihar--live-sentinel-2-screening)
  - [5. Verified Benchmark \& Live Screening Summary](#5-verified-benchmark--live-screening-summary)
  - [6. How to Run Locally (Windows PowerShell \& Docker)](#6-how-to-run-locally-windows-powershell--docker)
    - [Prerequisites](#prerequisites)
    - [Step 1 — Run the Offline Verification Suite (59 Tests)](#step-1--run-the-offline-verification-suite-59-tests)
    - [Step 2 — Install Inference, GIS \& Web App Packages](#step-2--install-inference-gis--web-app-packages)
    - [Step 3 — Fetch Live Sentinel-2 Scene \& Run Real Model Screening](#step-3--fetch-live-sentinel-2-scene--run-real-model-screening)
    - [Step 4 — Launch the Interactive FastAPI + Leaflet Console](#step-4--launch-the-interactive-fastapi--leaflet-console)
    - [Step 5 — CLI Inference, Screening \& Optional Docker](#step-5--cli-inference-screening--optional-docker)
  - [7. API Reference](#7-api-reference)
  - [8. Repository Layout](#8-repository-layout)
  - [9. Honest Limitations, Licences \& Prior Work](#9-honest-limitations-licences--prior-work)

---

## 1. What This Project Does

Traditional clay brick kilns are major sources of particulate pollution across North India and the Indo-Gangetic Plain. Manually inspecting thousands of square kilometres of satellite imagery to locate kilns, distinguish kiln designs, and measure whether each site sits too close to villages, orchards, or other kilns is slow and error-prone.

This project automates the **first-pass screening workflow** in five connected stages:

1. **Audits and partitions satellite training data cleanly** so that nearby or overlapping images never leak between training, validation, and final testing.
2. **Detects and classifies kilns** into three structural technologies (`CFCBK`, `FCBK`, `Zigzag`) using an **oriented bounding box (OBB)** neural network (`YOLO11n-OBB`), which fits rotated rectangles around narrow, elongated kilns.
3. **Processes full-scene GeoTIFF satellite imagery** with sliding windows, merges duplicate boxes across tile borders using exact polygon geometry, and exports `EPSG:4326` GeoJSON polygons.
4. **Screens detections in metric coordinates (`EPSG:32643` / PostGIS)** against verified Delhi NCT (DPCC / MPD-2021) and national MoEFCC (`G.S.R. 143(E)`) siting rules using OpenStreetMap (OSM) receptors.
5. **Visualizes detections, distance buffers, and model reliability** in a FastAPI + Leaflet web console where analysts can inspect live detections or upload their own GeoTIFFs.

---

## 2. Brick Kiln Types & Why Orientation Matters

| Code | Technology Name | Visual / Policy Context | Benchmark Share (Train Boxes) |
|---|---|---|---:|
| **`FCBK`** | Fixed Chimney Bull's Trench Kiln | Oval/elongated trench kiln with fixed chimney; higher emissions, targeted for conversion | `34,292` (53.8%) |
| **`Zigzag`** | Zig-Zag Kiln (Natural / Induced Draft) | Rectangular/chamfered air-path kiln mandated by MoEFCC / CAQM for lower emissions | `27,463` (43.1%) |
| **`CFCBK`** | Circular Fixed Chimney Bull's Trench Kiln | Circular trench kiln; rarest class in dataset | `2,032` (3.2%) |

**Why Oriented Bounding Boxes (OBB)?**
At `10 m/pixel` (Sentinel-2 resolution), a typical kiln is only **`~4.85 × 9.94` pixels** (`~48 m × 99 m`) and rotated at arbitrary compass angles. Standard axis-aligned boxes include large patches of surrounding farmland and merge adjacent structures; rotated OBBs tightly bound each kiln's footprint.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["SentinelKilnDB<br/>(114,300 tiles, 128x128 RGB)"] --> B["Phase 2: Audit & Spatial Split v2<br/>(2,500 m centre guard, IN-BR sealed)"]
    B --> C["Phase 3-5: YOLO11n-OBB (256 px)<br/>baseline_256_seed42"]
    D["Sentinel-2 L2A GeoTIFF<br/>(Explicit CRS + Affine)"] --> E["Phase 6: Tiled Inference (128x128, stride 96)<br/>RGB->BGR + Convex OBB NMS -> GeoJSON"]
    C --> E
    E --> F["Phase 7: Metric Screening (EPSG:32643 / PostGIS)<br/>DPCC MPD-2021 & MoEFCC G.S.R. 143(E)"]
    G["OSM Overpass Receptors<br/>(ODbL Proxies)"] --> F
    F --> H["Phase 8: FastAPI + Leaflet UI<br/>Live Map, Val Gallery & GeoTIFF Upload"]
```

---

## 4. Technical Deep Dive (Phases 1–9)

### Phase 1–2: Dataset Audit, Georeferencing Limits & Leakage-Free Spatial Split

- **Dataset & Provenance:** `SustainabilityLabIITGN/SentinelKilnDB`, pinned to immutable commit `48242579f58fbec5b40316f9eb03aac573676f2e` (`3,742,834,436` bytes verified across `train.parquet`, `val.parquet`, `test.parquet` in [dataset_manifest.json](artifacts/dataset_manifest.json)).
- **Schema & Label Geometry (`src/kiln_monitor/audit.py`):**
  - Scanned all `71,856` train tiles (`63,787` boxes, `24,642` negative tiles) and `23,952` validation tiles (`21,042` boxes, `8,214` negative tiles). All `95,808` development images decode as `128×128` RGB PNGs.
  - Many source annotations are valid **convex quadrilaterals** rather than exact pixel-space rectangles (enclosing-rectangle IoU median `~0.978`). Original labels are preserved untouched; Ultralytics internally converts quadrilaterals to minimum-area rotated rectangles via OpenCV, so all reported AP values are **fitted-rectangle AP**.
- **Critical Audit Discoveries (`artifacts/audit/audit.json`):**
  1. **Spatial leakage in published splits:** Rounded-centre haversine checks at `1,900 m` revealed `70,534` `train–val`, `55,168` `test–train`, and `18,344` `test–val` neighbouring pairs crossing the original published splits.
  2. **Duplicate constant-image group:** `1` identical-image SHA256 group (`5c450eda...`) spanned `16` original train and `2` original validation tiles.
  3. **Unresolved benchmark georeferencing (`docs/georeferencing-evidence.md`):** Released Parquet files lack CRS, affine transforms, timestamps, or source tile IDs; filenames use 4-decimal rounded centres (`lat_lon.png`, ~`5 m` rounding uncertainty alone). **Design rule:** Never fabricate GeoTIFF transforms from benchmark filenames; use benchmark tiles strictly in image space, and require explicit CRS + affine transforms for mapped inference.
- **Leakage-Controlled Spatial Split v2 (`src/kiln_monitor/spatial_split.py`, `configs/spatial_split_v2.json`):**
  - Boundaries: `geoBoundaries gbOpen / DataMeet India ADM1` (2011, 36 units, `46,170,854` bytes, SHA256 `47aa0acb...`), downloaded with GitHub media/raw fallback and verified checksums.
  - Controls applied:
    - Excluded the audited constant-image SHA256 group.
    - Applied a `±0.05°` bounding-box boundary guard (`9,186` tiles quarantined).
    - Applied a **`2,500 m` spherical candidate-centre exclusion guard** between any development tile and any original test centre (`24,633` tiles quarantined), and between `train` and `val` centres.
    - Quarantined all development rows falling inside `IN-BR` (`Bihar`), reserving **only original published `test` rows in Bihar (`1,363` tiles)** as the sealed final test set.

| Split v2 Partition | States | Tiles | Negative Tiles | CFCBK | FCBK | Zigzag |
|---|---|---:|---:|---:|---:|---:|
| **Train** | `IN-UP`, `IN-RJ`, `IN-WB`, `IN-PB`, `IN-AS`, `IN-JH` | `19,302` | `1,627` (8.4%) | `1,338` | `12,947` | `7,898` |
| **Validation** | `IN-GJ` (`1,597`) + `IN-HR` (`1,122`) | `2,719` | `872` (32.1%) | `43` | `916` | `1,487` |
| **Final Test (Sealed)** | `IN-BR` (original test split only) | `1,363` | `160` (11.7%) | `8` | `444` | `1,035` |

---

### Phase 3: Tiny-Object Diagnosis & Baseline Detector

Before full training, a 16-image (`23`-box) memorisation diagnostic in [02_baseline_gpu.ipynb](notebooks/02_baseline_gpu.ipynb) uncovered why native `128 px` training underperformed (`mAP50 ≈ 0.589 → 0.842`):

- Inspecting Ultralytics `RotatedTaskAlignedAssigner` directly showed **`5 / 23` boxes (all `FCBK`) received zero candidate anchor centres** at `128 px` because anchor strides (`8, 16, 32`) skipped narrow `~4.8 px` boxes.
- Upscaling input to `256 px` reduced zero-candidate boxes to **`0 / 23`** and raised 300-epoch subset memorisation `mAP50` from `0.842` (`128 px`) to **`0.979`** (`mAP50–95 ≈ 0.970`) ([diagnostic-review.md](docs/diagnostic-review.md)).

<details>
<summary>Full Baseline Training Configuration & Hardware Metadata (`baseline_256_seed42`)</summary>

- **Model & Weights:** `yolo11n-obb.pt` (SHA256 `b62898ebf38940ca4df323863e45ee9d84a1a46d5d11ebdde529fb33aa9f3a32`, 2.66M parameters, 6.7 GFLOPs)
- **Environment:** Google Colab Tesla T4 (14.9 GB VRAM), Python `3.13.18`, `torch 2.8.0+cu128`, `ultralytics 8.3.228`
- **Hyperparameters:** `imgsz=256`, `batch=32`, `optimizer=AdamW`, `lr0=0.001`, `lrf=0.01`, `nbs=64`, `warmup_epochs=3.0`, `weight_decay=0.0005`, `amp=False`, `seed=42`, `epochs=100`, `patience=20`, all augmentations disabled (`0.0`)
- **Run Result:** Early-stopped at epoch `24` (best checkpoint at epoch `4`, wall time `0.869 h` / ~52 min); `best.pt` SHA256 `4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81`
- **T4 Validation Timing (batch 32):** `0.238 ms` preprocess, `1.219 ms` inference, `2.747 ms` postprocess per image (framework-only timing, not end-to-end pipeline latency)

</details>

---

### Phase 4: Controlled Augmentation Experiment

Configured in [augmentation_v1.json](configs/experiments/augmentation_v1.json) and enforced by `verify_baseline_arguments(...)` in [experiments.py](src/kiln_monitor/experiments.py) so every hyperparameter, seed, weight hash, and dataset split stayed identical except:
- `fliplr = 0.5`, `flipud = 0.5`, `hsv_s = 0.2`, `hsv_v = 0.2` (rotation, scale, translation, mosaic, mixup, copy-paste kept `0.0`).

**Result (`augmentation_v1_seed42`, 46 epochs, `1.762 h` / `6,375.7 s`, best epoch `26`):**
Aggregate validation `mAP50–95` **dropped from `0.3594` to `0.333` (`-0.0264`)**, driven largely by `FCBK` (`0.2490 → 0.184`). Why? Vertical flips invert solar shadow orientation relative to kiln walls, while saturation/brightness jitter alters subtle fired-soil vs. background spectral cues.

**Decision:** Keep **`baseline_256_seed42`** as the production baseline (`augmentation_v1` preserved as a verified negative experiment in [augmentation_v1_from_notebook.json](artifacts/phase4_review/augmentation_v1_from_notebook.json)). Remaining GPU-intensive ablations (`512 px`, `yolo11s-obb`, class-imbalance loss, alternative detector) were deferred after free-tier Colab GPU quota exhausted.

---

### Phase 5: Geographic Generalisation & Domain Shift

Implemented in [geo_eval.py](src/kiln_monitor/geo_eval.py) ([geo_eval_report.json](artifacts/phase5/geo_eval_report.json)):

- **Leakage Checks Passed:** `0` shared train/val SHA256 hashes, `0` train tiles within `2,500 m` of val (actual minimum **`12,414.97 m`**), `0` dev tiles within `2,500 m` of any original test centre (actual minimums `2,500.13 m` train / `2,500.02 m` val).
- **Why Regional AP Diverges Sharply:**

| State (Partition) | Tiles | Negative Share | CFCBK Boxes | FCBK Boxes | Zigzag Boxes | Baseline AP Summary |
|---|---:|---:|---:|---:|---:|---|
| **`IN-UP`** (Train) | 11,033 | 3.97% | 1,259 (94.1% of train) | 7,960 | 4,133 | Dominates CFCBK training signal |
| **`IN-PB`** (Train) | 1,707 | 0.00% | 4 | 355 | 1,618 | Pure positive, Zigzag-heavy |
| **`IN-WB`** (Train) | 1,951 | 0.00% | 43 | 973 | 1,802 | Pure positive, mixed |
| **`IN-AS` / `IN-JH` / `IN-RJ`** (Train) | 4,611 | 20.8–36.2% | 32 | 3,659 | 345 | Supply 73% of train negative tiles |
| **`IN-GJ`** (Val) | 1,597 | **54.60%** | 43 | **815** | 29 | `FCBK AP50 0.6174`, `CFCBK 0.5622`, `Zigzag 0.0860` (`n=29`) |
| **`IN-HR`** (Val) | 1,122 | **0.00%** | 0 | 101 | **1,458** | `Zigzag AP50 0.8823`, `FCBK 0.0547` (`n=101`), `CFCBK null` |

Pooled validation `mAP50` (`0.5461`) masks strong class-mix sensitivity: `IN-GJ` tests background rejection (`872` empty tiles) and `FCBK`, whereas `IN-HR` (bordering Delhi) tests `Zigzag` density but lacks negative tiles and `CFCBK`.

---

### Phase 6: Large-Area GeoTIFF Inference & Oriented Polygon NMS

Implemented in [inference.py](src/kiln_monitor/inference.py) and [geo_export.py](src/kiln_monitor/geo_export.py):

1. **Scale-Consistent Tiling (`generate_windows`):** Crops `128×128` pixel patches (`stride=96`, 25% overlap + trailing-edge alignment) so 10 m/px Sentinel-2 imagery matches SentinelKilnDB's exact ground scale (`1.28 km × 1.28 km`) before Ultralytics upscales each patch to `imgsz=256`.
2. **Channel-Order Safeguard (`UltralyticsObbPredictor`):** Ultralytics treats `numpy.ndarray` inputs as OpenCV BGR; `UltralyticsObbPredictor` explicitly converts `RGB → BGR` so GeoTIFF bands match PIL/PNG training order (verified by unit test and live validation parity).
3. **Exact Convex Polygon NMS (`deduplicate_detections`):** Maps local rotated OBB corners to full-raster coordinates and deduplicates overlapping seam detections using exact **Sutherland-Hodgman convex polygon clipping + Shoelace IoU** (`iou_threshold=0.5`).
4. **CRS-Safe GeoJSON Export (`detections_to_geojson`):** Transforms world polygon corners from source CRS (e.g., `EPSG:32643`) to `EPSG:4326` via `pyproj.Transformer(..., always_xy=True)`. Rejects non-4326 exports if `pyproj` is absent rather than approximating transforms.

---

### Phase 7: Verified Siting Rules, OSM Receptors & Metric / PostGIS Screening

Implemented in [delhi_nct_rules.json](configs/rules/delhi_nct_rules.json), [rules.py](src/kiln_monitor/rules.py), [receptors.py](src/kiln_monitor/receptors.py), [screening.py](src/kiln_monitor/screening.py), and [postgis_screening.sql](sql/postgis_screening.sql):

| Rule ID | Legal Authority & Date | Screening Logic | Mandatory Caveat |
|---|---|---|---|
| `DPCC_MPD_DELHI_PROHIBITED` | DPCC / Master Plan for Delhi (MPD-2021) | Flags detections inside the `IN-DL` research boundary ([delhi_nct_boundary_research.geojson](configs/delhi_nct_boundary_research.geojson)) | Satellite appearance cannot verify fresh earth, coal fuel, consent, or active status |
| `MOEFCC_GSR_143E_HABITATION_ORCHARD` | MoEFCC `G.S.R. 143(E)` (`2022-02-22`) | Flags kilns `< 800 m` from OSM `habitation_proxy` or `fruit_orchard` | OSM data is incomplete; individual buildings are not legal habitation |
| `MOEFCC_GSR_143E_INTER_KILN` | MoEFCC `G.S.R. 143(E)` (`2022-02-22`) | Flags kilns `< 1,000 m` from another detected kiln | Does not establish establishment dates or licence priority |
| `MOEFCC_GSR_143E_TECH_REVIEW` | MoEFCC `G.S.R. 143(E)` & CAQM NCR | Flags `FCBK` / `CFCBK` predictions for technology/conversion review | Model has measured `FCBK ↔ Zigzag` regional class confusion |

- **Metric Distance Measurement:** Uses `pyproj` + `shapely` in **`EPSG:32643` (WGS 84 / UTM Zone 43N)** when installed (`metric_crs_epsg_32643_shapely`), with an explicitly labelled spherical point-to-segment fallback for zero-GIS environments.
- **PostGIS Ready:** [sql/postgis_screening.sql](sql/postgis_screening.sql) provides `GIST`-indexed tables and the `kiln_compliance_screening` view using `ST_Transform(..., 32643)` and `ST_DWithin` cross-checked against `geography` distance.

---

### Phase 8: FastAPI Backend & Interactive Map Console

Implemented in [app.py](src/kiln_monitor/app.py) and [src/kiln_monitor/static/](src/kiln_monitor/static/index.html):

- **Siting Map View:** Leaflet map showing screened detections, `800 m` / `1,000 m` buffer rings, OSM receptor proxies, `IN-DL` research boundary, live class/confidence/status filters, GeoJSON upload (`POST /api/screen`), and **live GeoTIFF CPU inference (`POST /api/infer-geotiff`)**.
- **Real Model Detections Tab:** Displays live `baseline_256_seed42` CPU predictions (red OBBs) overlaid against SentinelKilnDB ground truth (green OBBs) on held-out `IN-HR` and `IN-GJ` validation tiles ([real_val_preview](artifacts/real_val_preview/manifest.json)).

---

### Phase 9: Sealed Final Test (Bihar) & Live Sentinel-2 Screening

After freezing all model weights, preprocessing, and screening thresholds:

- **One-Shot Sealed Bihar (`IN-BR`) Test (`scripts/run_final_test.py` -> [bihar_test_metrics.json](artifacts/final_test/bihar_test_metrics.json)):**
  - `1,363` test tiles (`1,487` ground-truth boxes; `160` negative tiles) evaluated on CPU (`workers=0`, `imgsz=256`).
  - **Aggregate:** Precision `0.5204`, Recall `0.5897`, mAP50 `0.5294`, **mAP50–95 `0.3956`** (`Zigzag AP50 0.7387`, `FCBK AP50 0.2641`, `CFCBK AP50 0.5854` on 8 boxes).
  - **Negative tiles:** `8 / 160` (`5.0%`) produced unmatched detections at `conf=0.25, iou=0.7`.
- **Live Sentinel-2 L2A North Delhi / Sonipat Crop (`scripts/fetch_delhi_scene.py` -> [screened_detections.geojson](artifacts/live_demo/screened_detections.geojson)):**
  - Scene `S2C_43RFM_20261129_0_L2A` (`2026-11-29T05:41:06Z`, `EPSG:32643`, 2–98% stretch, `77.02–77.14°E, 28.80–28.91°N`).
  - Produced **`42` deduplicated detections** (`40` FCBK, `1` Zigzag, `1` CFCBK; top confidence `0.764`), with `14` inside `IN-DL` research boundary and `28` outside (`0` Overpass receptors returned in crop bbox).

---

## 5. Verified Benchmark & Live Screening Summary

| Run / Dataset | Tiles | Boxes | Precision | Recall | mAP50 | mAP50–95 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_256_seed42` (Dev Pooled) | 2,719 | 2,446 | `0.5267` | `0.6226` | `0.5461` | `0.3594` | Best epoch `4` (`0.869 h` on T4) |
| `baseline_256_seed42` (`IN-GJ`) | 1,597 | 887 | `0.4460` | `0.5641` | `0.4219` | `0.2639` | `872` negative tiles |
| `baseline_256_seed42` (`IN-HR`) | 1,122 | 1,559 | `0.4373` | `0.7303` | `0.4685` | `0.3269` | `0` negative tiles; `CFCBK` absent |
| `augmentation_v1_seed42` (Dev Pooled) | 2,719 | 2,446 | `0.558` | `0.569` | `0.531` | `0.333` | `-0.0264` delta; rejected |
| **`baseline_256_seed42` (Sealed Bihar Test)** | **1,363** | **1,487** | **`0.5204`** | **`0.5897`** | **`0.5294`** | **`0.3956`** | **`5.0%` neg-tile prediction rate (`8/160`)** |

<details>
<summary>Baseline Training Curves & Normalized Confusion Matrix</summary>

![Baseline training curves](docs/figures/baseline_training_curves.png)
![Baseline confusion matrix](docs/figures/baseline_confusion_matrix.png)

</details>

---

## 6. How to Run Locally (Windows PowerShell & Docker)

### Prerequisites
- Python `3.13` (`.venv` on Windows 11/10)
- Optional: Docker Desktop for the PostgreSQL + PostGIS container stack

### Step 1 — Run the Offline Verification Suite (59 Tests)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Step 2 — Install Inference, GIS & Web App Packages

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.in
```

### Step 3 — Fetch Live Sentinel-2 Scene & Run Real Model Screening

```powershell
.\.venv\Scripts\python.exe scripts\fetch_delhi_scene.py
```

*(Downloads a cloud-free Copernicus Sentinel-2 L2A GeoTIFF crop over North Delhi / Sonipat from AWS Earth Search STAC, fetches OSM Overpass receptors, runs `baseline_256_seed42` tiled inference, and writes `artifacts/live_demo/screened_detections.geojson`.)*

### Step 4 — Launch the Interactive FastAPI + Leaflet Console

```powershell
.\.venv\Scripts\python.exe scripts\run_server.py
```

Open **`http://127.0.0.1:8000`** in your browser.

### Step 5 — CLI Inference, Screening & Optional Docker

```powershell
# Run tiled inference on any RGB GeoTIFF (preserves CRS & affine)
.\.venv\Scripts\python.exe scripts\run_geotiff_inference.py `
  --geotiff path\to\scene_rgb.tif `
  --weights artifacts\models\baseline_256_seed42_best.pt `
  --expected-sha256 4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81 `
  --output artifacts\detections.geojson

# Screen any detections GeoJSON against Delhi NCT / MoEFCC G.S.R. 143(E)
.\.venv\Scripts\python.exe scripts\screen_compliance.py `
  --detections artifacts\detections.geojson `
  --output artifacts\screened.geojson

# Optional Docker + PostGIS deployment (untested locally where Docker CLI is absent)
docker compose up --build
```

---

## 7. API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, flag invariant, weights & live-demo readiness |
| `GET` | `/api/rules` | Verified DPCC / MoEFCC `G.S.R. 143(E)` rule configuration |
| `GET` | `/api/boundary` | `IN-DL` research boundary GeoJSON |
| `GET` | `/api/metrics` | Phase 3–5 regional generalisation & leakage verification telemetry |
| `GET` | `/api/fixture` | Returns live screened Sentinel-2 GeoJSON if present, else labelled synthetic fixture |
| `GET` | `/api/val-preview` | Metadata for real CPU `best.pt` validation overlays (`IN-HR` / `IN-GJ`) |
| `GET` | `/api/val-preview/image/{filename}` | Serves real validation overlay PNG |
| `POST` | `/api/screen` | Screens an uploaded GeoJSON `FeatureCollection` against rules & receptors |
| `POST` | `/api/infer-geotiff?filename=...&conf=0.25` | Accepts raw `.tif` bytes, runs tiled `YOLO11n-OBB` CPU inference + `EPSG:32643` screening |

---

## 8. Repository Layout

```text
├── .github/workflows/ci.yml      # GitHub Actions CI: compileall, 59 tests, config schema checks
├── configs/
│   ├── experiments/              # Phase 4 controlled augmentation recipe (augmentation_v1.json)
│   ├── rules/                    # Verified DPCC & MoEFCC G.S.R. 143(E) rules (delhi_nct_rules.json)
│   ├── delhi_nct_boundary_research.geojson
│   └── spatial_split_v2.json
├── docs/
│   ├── figures/                  # Baseline training curves & confusion matrix
│   ├── technical-report.md       # Consolidated engineering report (Phases 1–9)
│   └── ...                       # Audit, georeferencing, split, diagnostic, baseline, Phase 4 & 5 docs
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 02_baseline_gpu.ipynb     # Diagnostics, baseline, regional eval & Phase 4 Exp 1 outputs
├── scripts/                      # Setup, acquisition, audit, split, Phase 5 eval, live fetch, server, final test
├── sql/postgis_screening.sql     # PostGIS EPSG:32643 / geography screening schema & view
├── src/kiln_monitor/
│   ├── audit.py                  # Parquet & OBB geometry audit
│   ├── spatial_split.py          # Boundary polygon & 2,500 m spherical guard partitioning
│   ├── experiments.py            # Fixed-control verification guard
│   ├── geo_eval.py               # Phase 5 leakage & state-support verification
│   ├── inference.py              # Sliding-window tiling, RGB->BGR fix, convex OBB polygon NMS
│   ├── geo_export.py             # CRS-safe EPSG:4326 GeoJSON exporter
│   ├── rules.py / receptors.py / screening.py  # Rule validation, Overpass client & EPSG:32643 screening
│   └── app.py & static/          # FastAPI service + interactive Leaflet UI
├── tests/                        # 59 unit & end-to-end integration tests
├── Dockerfile & docker-compose.yml
├── CONTRIBUTING.md
└── NOTICE.md
```

---

## 9. Honest Limitations, Licences & Prior Work

- **Model & Domain Limits:** `FCBK` recall/precision degrades sharply in `IN-HR` (`AP50 0.0547`) and `IN-BR` (`AP50 0.2641`), and `CFCBK` validation/test support is small (`43` val / `8` test boxes). Multi-seed runs, `512 px` training, and `yolo11s-obb` remain unrun due to free Colab GPU quota limits.
- **Spatial & Legal Limits:** `IN-DL` boundaries are a 2011 research snapshot (`geoBoundaries / DataMeet`, `CC BY 2.5 India`), not legal revenue boundaries. OSM Overpass coverage varies by region and cannot prove absence of habitation or orchards.
- **Container Runtime:** `Dockerfile`, `docker-compose.yml`, and `sql/postgis_screening.sql` follow standard production patterns but were not executed locally because Docker and PostgreSQL were not installed on `PATH`.
- **Licences ([NOTICE.md](NOTICE.md)):**
  - `SentinelKilnDB`: Hugging Face lists `CC BY-NC 4.0`; benchmark GitHub README lists `CC BY-NC-SA 4.0` (discrepancy documented; noncommercial use only).
  - `Ultralytics` & `yolo11n-obb.pt`: `AGPL-3.0` / commercial dual licence (DOTA OBB pretraining provenance).
  - `OpenStreetMap`: `© OpenStreetMap contributors` (`ODbL`).
- **Prior Work:** Combining satellite brick-kiln detection with proximity compliance screening and regional generalisation builds directly on [arXiv:2402.13796](https://arxiv.org/abs/2402.13796) and `SentinelKilnDB`.
