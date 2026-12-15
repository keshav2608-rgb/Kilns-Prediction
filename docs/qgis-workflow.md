# QGIS Workflow — Brick Kiln Compliance Monitor

This guide explains how to inspect detections, Sentinel-2 imagery, Delhi NCT boundaries, and OSM receptors interactively in QGIS 3.x.

## 1. Generate the portable QGIS project

```powershell
.\.venv\Scripts\python.exe scripts\build_qgis_project.py
```

This creates `artifacts/qgis/delhi_kiln_monitor.qgs` using **EPSG:32643 (WGS 84 / UTM Zone 43N)** so desktop distance measurements (`Measure Line`) read directly in metres.

## 2. Included Layers

1. **Sentinel-2 L2A RGB Crop (`artifacts/live_demo/delhi_ncr_s2_rgb.tif`)** — projected 10 m raster with preserved affine transform (`EPSG:32643`).
2. **Screened Kiln Candidates (`artifacts/live_demo/screened_detections.geojson`)** — oriented detection polygons with `class_name`, `confidence`, `compliance_status`, and triggered-rule attributes.
3. **OSM Receptor Proxies (`artifacts/live_demo/delhi_ncr_receptors.geojson`)** — crowd-sourced residential areas, orchards, and schools/hospitals (ODbL). Remember: missing receptors never establish compliance.
4. **Delhi NCT Research Boundary (`configs/delhi_nct_boundary_research.geojson`)** — `geoBoundaries 2011` reference boundary (`IN-DL`).
5. **OpenStreetMap Standard Basemap** — optional XYZ reference layer for urban/road verification.

## 3. Manual Inspection Checklist in QGIS

- Set **Project → Properties → CRS** to `EPSG:32643` for metre measurements, or `Measurements → Ellipsoid` to WGS 84.
- Load **QuickOSM** plugin to query additional local habitation polygons (`landuse=residential`, `building=residential`, `amenity=school`) around flagged detections when the cached Overpass layer has sparse coverage.
- Visually cross-check OBB alignment against visible brick-kiln chimneys and trench rings on high-resolution imagery before marking a detection as field-verified.
