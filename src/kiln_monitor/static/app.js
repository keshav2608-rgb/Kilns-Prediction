(function () {
  const REQUIRED_FLAG = "potential violation, needs field verification";
  let map = null;
  let boundaryLayer = null;
  let detectionsLayer = null;
  let buffersLayer = null;
  let receptorsLayer = null;

  let currentScreened = null;
  let currentReceptors = null;

  function initMap() {
    if (typeof L === "undefined") {
      document.getElementById("map").innerHTML =
        '<div style="padding:24px;color:#fca5a5;">Leaflet library failed to load offline. Screening API endpoints remain available.</div>';
      return;
    }
    map = L.map("map", { zoomControl: true }).setView([28.72, 77.12], 10);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors (ODbL)",
    }).addTo(map);
    boundaryLayer = L.layerGroup().addTo(map);
    buffersLayer = L.layerGroup().addTo(map);
    receptorsLayer = L.layerGroup().addTo(map);
    detectionsLayer = L.layerGroup().addTo(map);
  }

  function featureCentroid(feature) {
    const p = feature.properties || {};
    if (typeof p.centroid_lat === "number" && typeof p.centroid_lon === "number") {
      return [p.centroid_lat, p.centroid_lon];
    }
    const ring = feature.geometry.coordinates[0];
    const pts = ring.slice(0, -1);
    const lon = pts.reduce((a, b) => a + b[0], 0) / pts.length;
    const lat = pts.reduce((a, b) => a + b[1], 0) / pts.length;
    return [lat, lon];
  }

  function renderBoundary(boundaryGeoJson) {
    if (!map || !boundaryLayer) return;
    boundaryLayer.clearLayers();
    L.geoJSON(boundaryGeoJson, {
      style: {
        color: "#38bdf8",
        weight: 2,
        dashArray: "6 4",
        fillColor: "#38bdf8",
        fillOpacity: 0.05,
      },
    })
      .bindPopup("Delhi NCT (IN-DL) research boundary · geoBoundaries 2011")
      .addTo(boundaryLayer);
  }

  function renderReceptors(receptorsGeoJson) {
    if (!map || !receptorsLayer) return;
    receptorsLayer.clearLayers();
    if (!receptorsGeoJson || !receptorsGeoJson.features) return;
    L.geoJSON(receptorsGeoJson, {
      pointToLayer: (feat, latlng) =>
        L.circleMarker(latlng, {
          radius: 6,
          color: "#f59e0b",
          fillColor: "#f59e0b",
          fillOpacity: 0.7,
        }),
      onEachFeature: (feat, layer) => {
        const p = feat.properties || {};
        layer.bindPopup(
          `<strong>${p.name || "OSM Receptor"}</strong><br/>Category: ${p.category || "proxy"}`
        );
      },
    }).addTo(receptorsLayer);
  }

  function renderFiltered() {
    if (!currentScreened) return;
    const clsVal = document.getElementById("classFilter").value;
    const statusVal = document.getElementById("statusFilter").value;
    const minConf = parseFloat(document.getElementById("confSlider").value);
    const showBuffers = document.getElementById("toggleBuffers").checked;

    const features = (currentScreened.features || []).filter((f) => {
      const p = f.properties || {};
      const flagged = p.compliance_status === REQUIRED_FLAG;
      if (clsVal !== "ALL" && p.class_name !== clsVal) return false;
      if (statusVal === "FLAGGED" && !flagged) return false;
      if ((p.confidence || 0) < minConf) return false;
      return true;
    });

    const meta = currentScreened.metadata || {};
    document.getElementById("kpiTotal").textContent = String(meta.total_detections ?? features.length);
    document.getElementById("kpiFlagged").textContent = String(meta.flagged_potential_violations ?? 0);
    document.getElementById("kpiCrs").textContent = meta.metric_crs || "EPSG:32643";
    document.getElementById("filteredCount").textContent = `${features.length} shown`;

    if (detectionsLayer && buffersLayer) {
      detectionsLayer.clearLayers();
      buffersLayer.clearLayers();
      features.forEach((f) => {
        const p = f.properties || {};
        const flagged = p.compliance_status === REQUIRED_FLAG;
        const color = flagged ? "#ef4444" : "#22c55e";
        const [lat, lon] = featureCentroid(f);

        if (showBuffers) {
          L.circle([lat, lon], {
            radius: 800,
            color: "#f59e0b",
            weight: 1,
            dashArray: "4 4",
            fillOpacity: 0.03,
          }).addTo(buffersLayer);
          L.circle([lat, lon], {
            radius: 1000,
            color: "#94a3b8",
            weight: 1,
            dashArray: "2 4",
            fillOpacity: 0,
          }).addTo(buffersLayer);
        }

        const triggersHtml = (p.triggered_rules || [])
          .map((t) => `<li><strong>${t.rule_id}</strong>: ${t.reason}</li>`)
          .join("");
        const popupHtml = `
          <div style="min-width:220px">
            <strong>${p.kiln_id || f.id}</strong> (${p.class_name}, conf ${(p.confidence || 0).toFixed(2)})<br/>
            <span>Status: <strong>${p.compliance_status}</strong></span><br/>
            <span>Source: ${p.georeference_source || ""}</span><br/>
            <span>Method: <code>${p.measurement_method || ""}</code></span>
            ${triggersHtml ? `<ul>${triggersHtml}</ul>` : ""}
          </div>`;

        L.circleMarker([lat, lon], {
          radius: 8,
          color,
          weight: 2,
          fillColor: color,
          fillOpacity: 0.75,
        })
          .bindPopup(popupHtml)
          .addTo(detectionsLayer);
      });
    }

    const listEl = document.getElementById("detectionList");
    listEl.innerHTML = "";
    features.forEach((f) => {
      const p = f.properties || {};
      const flagged = p.compliance_status === REQUIRED_FLAG;
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "detection-item";
      btn.innerHTML = `
        <div class="det-top">
          <span>${p.kiln_id || f.id} · ${p.class_name}</span>
          <span class="status-pill ${flagged ? "pill-flag" : "pill-clear"}">${flagged ? "Flagged" : "No trigger"}</span>
        </div>
        <div class="det-sub">conf ${(p.confidence || 0).toFixed(2)} · ${(p.triggered_rules || []).length} rule trigger(s) · ${p.jurisdiction_match || ""}</div>
      `;
      btn.addEventListener("click", () => {
        switchTab("map");
        if (map) {
          const [lat, lon] = featureCentroid(f);
          map.setView([lat, lon], 14);
        }
      });
      li.appendChild(btn);
      listEl.appendChild(li);
    });
  }

  async function loadValPreview() {
    const res = await fetch("/api/val-preview");
    if (!res.ok) return;
    const data = await res.json();
    const grid = document.getElementById("valPreviewGrid");
    grid.innerHTML = "";
    if (!data.samples || !data.samples.length) {
      grid.innerHTML = '<p class="muted">No validation previews generated yet.</p>';
      return;
    }
    document.getElementById("valPreviewNote").textContent =
      `${data.source} — ${data.georeference_note} (Green = Ground Truth, Red = Predicted)`;

    data.samples.forEach((s) => {
      const card = document.createElement("article");
      card.className = "val-card";
      const predSummary = s.predictions.length
        ? s.predictions.map((p) => `${p.class_name} (${p.confidence})`).join(", ")
        : "None ≥ 0.25";
      const gtSummary = s.gt_classes.length ? s.gt_classes.join(", ") : "Negative tile";
      card.innerHTML = `
        <img src="/api/val-preview/image/${encodeURIComponent(s.overlay_file)}" alt="Validation overlay ${s.image_name}" />
        <div><strong>${s.state_iso} · ${s.image_name}</strong></div>
        <div class="val-meta">GT: ${gtSummary}</div>
        <div class="val-meta">Pred: ${predSummary}</div>
      `;
      grid.appendChild(card);
    });
  }

  function switchTab(which) {
    const mapView = document.getElementById("mapView");
    const valView = document.getElementById("valPreviewView");
    const tabMapBtn = document.getElementById("tabMapBtn");
    const tabValBtn = document.getElementById("tabValBtn");
    if (which === "val") {
      mapView.classList.add("hidden-view");
      valView.classList.remove("hidden-view");
      tabMapBtn.classList.remove("tab-active");
      tabValBtn.classList.add("tab-active");
    } else {
      valView.classList.add("hidden-view");
      mapView.classList.remove("hidden-view");
      tabValBtn.classList.remove("tab-active");
      tabMapBtn.classList.add("tab-active");
      if (map) setTimeout(() => map.invalidateSize(), 50);
    }
  }

  async function loadInitialData() {
    const [boundaryRes, metricsRes, fixtureRes] = await Promise.all([
      fetch("/api/boundary"),
      fetch("/api/metrics"),
      fetch("/api/fixture"),
    ]);
    if (boundaryRes.ok) {
      renderBoundary(await boundaryRes.json());
    }
    if (metricsRes.ok) {
      const m = await metricsRes.json();
      const pooled = m.baseline_generalisation?.pooled_val?.raw_metrics || {};
      const gj = m.baseline_generalisation?.regional_val?.["IN-GJ"]?.raw_metrics || {};
      const hr = m.baseline_generalisation?.regional_val?.["IN-HR"]?.raw_metrics || {};
      if (pooled["metrics/mAP50-95(B)"]) {
        document.getElementById("kpiMap").textContent = pooled["metrics/mAP50-95(B)"].toFixed(3);
      }
      document.getElementById("modelTelemetry").innerHTML = `
        <div class="telemetry-row"><span>Model</span><span class="mono">${m.selected_model || "baseline_256_seed42"}</span></div>
        <div class="telemetry-row"><span>Pooled val mAP50</span><span class="mono">${(pooled["metrics/mAP50(B)"] || 0).toFixed(4)}</span></div>
        <div class="telemetry-row"><span>Gujarat (IN-GJ) mAP50</span><span class="mono">${(gj["metrics/mAP50(B)"] || 0).toFixed(4)}</span></div>
        <div class="telemetry-row"><span>Haryana (IN-HR) mAP50</span><span class="mono">${(hr["metrics/mAP50(B)"] || 0).toFixed(4)}</span></div>
        <div class="telemetry-row"><span>Bihar test (IN-BR)</span><span class="mono">${m.test_isolation?.test_evaluated_in_phase5 ? "evaluated" : "sealed"}</span></div>
      `;
    }
    if (fixtureRes.ok) {
      const fx = await fixtureRes.json();
      currentScreened = fx.screened;
      currentReceptors = fx.receptors;
      const badge = document.getElementById("dataModeBadge");
      if (fx.mode === "live_geotiff") {
        badge.textContent = "Live Sentinel-2 + best.pt";
        badge.className = "badge badge-live";
        document.getElementById("uploadFeedback").textContent = "Loaded live Sentinel-2 GeoTIFF detections.";
      } else {
        badge.textContent = "Synthetic fixture";
        badge.className = "badge badge-warn";
        document.getElementById("uploadFeedback").textContent =
          "Showing synthetic map fixture. Open 'Real Model Detections' tab or upload a GeoTIFF (.tif).";
      }
      renderReceptors(currentReceptors);
      renderFiltered();
    }
  }

  async function handleGeoJsonUpload(file) {
    const feedback = document.getElementById("uploadFeedback");
    try {
      const text = await file.text();
      const geojson = JSON.parse(text);
      const res = await fetch("/api/screen", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ detections: geojson, receptors: currentReceptors }),
      });
      if (!res.ok) {
        const err = await res.json();
        feedback.textContent = err.detail || "Unable to screen uploaded GeoJSON.";
        return;
      }
      currentScreened = await res.json();
      const badge = document.getElementById("dataModeBadge");
      badge.textContent = "Uploaded GeoJSON";
      badge.className = "badge badge-live";
      feedback.textContent = `Screened ${currentScreened.features.length} detection(s) from ${file.name}.`;
      switchTab("map");
      renderFiltered();
    } catch (err) {
      feedback.textContent = "Could not parse uploaded JSON file.";
    }
  }

  async function handleGeoTiffUpload(file) {
    const feedback = document.getElementById("uploadFeedback");
    const minConf = parseFloat(document.getElementById("confSlider").value);
    feedback.textContent = `Running YOLO11n-OBB CPU inference on ${file.name}...`;
    try {
      const buf = await file.arrayBuffer();
      const url = `/api/infer-geotiff?filename=${encodeURIComponent(file.name)}&conf=${encodeURIComponent(minConf)}`;
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: buf,
      });
      if (!res.ok) {
        const err = await res.json();
        feedback.textContent = err.detail || "GeoTIFF inference failed.";
        return;
      }
      currentScreened = await res.json();
      const badge = document.getElementById("dataModeBadge");
      badge.textContent = "Live GeoTIFF + best.pt";
      badge.className = "badge badge-live";
      const meta = currentScreened.metadata || {};
      feedback.textContent =
        `Inferred ${currentScreened.features.length} deduplicated kiln(s) across ${meta.inference_windows || 1} window(s).`;
      switchTab("map");
      renderFiltered();
      if (currentScreened.features.length && map) {
        const [lat, lon] = featureCentroid(currentScreened.features[0]);
        map.setView([lat, lon], 13);
      }
    } catch (err) {
      feedback.textContent = "Failed to upload GeoTIFF for inference.";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMap();
    loadInitialData();
    loadValPreview();
    document.getElementById("tabMapBtn").addEventListener("click", () => switchTab("map"));
    document.getElementById("tabValBtn").addEventListener("click", () => switchTab("val"));
    document.getElementById("classFilter").addEventListener("change", renderFiltered);
    document.getElementById("statusFilter").addEventListener("change", renderFiltered);
    document.getElementById("toggleBuffers").addEventListener("change", renderFiltered);
    document.getElementById("confSlider").addEventListener("input", (e) => {
      document.getElementById("confValue").textContent = parseFloat(e.target.value).toFixed(2);
      renderFiltered();
    });
    document.getElementById("geojsonUpload").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) handleGeoJsonUpload(e.target.files[0]);
    });
    document.getElementById("geotiffUpload").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) handleGeoTiffUpload(e.target.files[0]);
    });
    document.getElementById("resetFixtureBtn").addEventListener("click", async () => {
      await loadInitialData();
    });
  });
})();
