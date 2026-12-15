import { useEffect, useMemo, useState } from "react";
import { Download, Layers, MapPin, Radar, Upload } from "lucide-react";
import {
  fetchBoundary,
  fetchFixture,
  fetchReport,
  fetchValPreview,
  inferGeoTiffFile,
  screenGeoJsonPayload,
} from "./api";
import { AnalyticsPanel } from "./components/AnalyticsPanel";
import { KilnDetailDrawer } from "./components/KilnDetailDrawer";
import { MapWorkspace } from "./components/MapWorkspace";
import type {
  KilnFeature,
  ReceptorsCollection,
  ReportPayload,
  ScreenedCollection,
  ValPreviewPayload,
} from "./types";

const REQUIRED_FLAG = "potential violation, needs field verification";

export function App() {
  const [screened, setScreened] = useState<ScreenedCollection | null>(null);
  const [receptors, setReceptors] = useState<ReceptorsCollection | null>(null);
  const [boundary, setBoundary] = useState<Record<string, unknown> | null>(null);
  const [report, setReport] = useState<ReportPayload | null>(null);
  const [valPreview, setValPreview] = useState<ValPreviewPayload | null>(null);
  const [dataMode, setDataMode] = useState<string>("loading");

  const [activeTab, setActiveTab] = useState<"map" | "analytics" | "validation">("map");
  const [districtFilter, setDistrictFilter] = useState("ALL");
  const [classFilter, setClassFilter] = useState("ALL");
  const [stateFilter, setStateFilter] = useState("ALL");
  const [minConf, setMinConf] = useState(0.25);

  const [showBuffers, setShowBuffers] = useState(true);
  const [showSchools, setShowSchools] = useState(true);
  const [showBuildings, setShowBuildings] = useState(true);
  const [showRoads, setShowRoads] = useState(false);
  const [colorBy, setColorBy] = useState<"status" | "class">("status");
  const [basemap, setBasemap] = useState<"osm" | "satellite">("osm");

  const [selectedKilnId, setSelectedKilnId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string>("");

  async function loadDefault() {
    try {
      const [fx, bnd, rep, vp] = await Promise.all([
        fetchFixture(),
        fetchBoundary().catch(() => null),
        fetchReport().catch(() => null),
        fetchValPreview().catch(() => null),
      ]);
      setScreened(fx.screened);
      setReceptors(fx.receptors);
      setDataMode(fx.mode);
      if (bnd) setBoundary(bnd);
      if (rep) setReport(rep);
      if (vp) setValPreview(vp);
      setFeedback("");
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Failed to load active layer");
    }
  }

  useEffect(() => {
    loadDefault();
  }, []);

  const districts = useMemo(() => {
    const set = new Set<string>();
    for (const f of screened?.features || []) {
      set.add(f.properties.district || "Unknown — district boundaries not supplied");
    }
    return [...set].sort();
  }, [screened]);

  const filteredFeatures = useMemo(() => {
    return (screened?.features || []).filter((f) => {
      const p = f.properties;
      const dName = p.district || "Unknown — district boundaries not supplied";
      if (districtFilter !== "ALL" && dName !== districtFilter) return false;
      if (classFilter !== "ALL" && p.class_name !== classFilter) return false;
      if (stateFilter !== "ALL" && p.assessment_state !== stateFilter) return false;
      return (p.confidence ?? 0) >= minConf;
    });
  }, [screened, districtFilter, classFilter, stateFilter, minConf]);

  const flaggedCount = useMemo(
    () => filteredFeatures.filter((f) => f.properties.compliance_status === REQUIRED_FLAG).length,
    [filteredFeatures]
  );

  const selectedKiln = useMemo(
    () => (screened?.features || []).find((f) => (f.properties.kiln_id || f.id) === selectedKilnId) || null,
    [screened, selectedKilnId]
  );

  async function handleGeoTiffUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setFeedback(`Running YOLO11n-OBB tiled inference on ${file.name}...`);
    try {
      const res = await inferGeoTiffFile(file, minConf);
      setScreened(res);
      setDataMode("live_geotiff");
      setSelectedKilnId(null);
      setFeedback(
        `Screened ${res.metadata.total_detections} detections (${res.metadata.skipped_windows_cloud_or_nodata ?? 0} masked windows skipped).`
      );
      fetchReport().then(setReport).catch(() => null);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "GeoTIFF inference failed");
    } finally {
      e.target.value = "";
    }
  }

  async function handleGeoJsonUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setFeedback(`Screening GeoJSON ${file.name}...`);
    try {
      const parsed = JSON.parse(await file.text());
      const res = await screenGeoJsonPayload(parsed);
      setScreened(res);
      setDataMode("uploaded_geojson");
      setSelectedKilnId(null);
      setFeedback(`Screened ${res.metadata.total_detections} features from ${file.name}.`);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Invalid GeoJSON payload");
    } finally {
      e.target.value = "";
    }
  }

  function handleVerifiedFeature(updated: KilnFeature) {
    setScreened((prev) => {
      if (!prev) return prev;
      const uid = updated.properties.kiln_id || updated.id;
      return {
        ...prev,
        features: prev.features.map((f) => ((f.properties.kiln_id || f.id) === uid ? updated : f)),
      };
    });
    fetchReport().then(setReport).catch(() => null);
  }

  function buildExportUrl(format: "geojson" | "csv" | "gpkg") {
    const params = new URLSearchParams({ format });
    if (districtFilter !== "ALL") params.set("district", districtFilter);
    if (classFilter !== "ALL") params.set("kiln_type", classFilter);
    return `/api/export?${params.toString()}`;
  }

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-canvas text-slate-100 md:flex-row">
      <aside
        aria-label="Screening controls and candidate queue"
        className="flex h-[46vh] w-full shrink-0 flex-col border-b border-white/10 bg-panel md:h-full md:w-[340px] md:border-b-0 md:border-r"
      >
        <header className="border-b border-white/10 px-4 py-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Radar className="h-5 w-5 text-amber-400" aria-hidden="true" />
              <div>
                <h1 className="text-sm font-bold tracking-tight text-slate-100">KilnWatch Delhi</h1>
                <p className="text-[11px] text-slate-400">GeoAI Compliance Monitor · EPSG:32643</p>
              </div>
            </div>
            <span
              className={`rounded px-2 py-0.5 font-mono text-[10px] uppercase ${
                dataMode === "synthetic_fixture"
                  ? "bg-amber-500/20 text-amber-300"
                  : "bg-sky-500/20 text-sky-300"
              }`}
            >
              {dataMode.replace(/_/g, " ")}
            </span>
          </div>
          <p className="mt-2 rounded border border-rose-500/25 bg-rose-950/20 px-2.5 py-1.5 text-[11px] leading-snug text-rose-200">
            Every flag means <strong>{REQUIRED_FLAG}</strong>. Missing OSM never proves compliance.
          </p>
        </header>

        <div className="grid grid-cols-3 gap-2 border-b border-white/10 px-4 py-2.5 tabular-nums">
          <div className="rounded bg-white/[0.03] px-2.5 py-1.5">
            <span className="block text-[10px] uppercase text-slate-400">Shown</span>
            <strong className="font-mono text-sm text-slate-100" data-testid="kpi-total">
              {filteredFeatures.length}
            </strong>
          </div>
          <div className="rounded bg-white/[0.03] px-2.5 py-1.5">
            <span className="block text-[10px] uppercase text-slate-400">Flagged</span>
            <strong className="font-mono text-sm text-rose-400" data-testid="kpi-flagged">
              {flaggedCount}
            </strong>
          </div>
          <div className="rounded bg-white/[0.03] px-2.5 py-1.5">
            <span className="block text-[10px] uppercase text-slate-400">Peak Dev F1</span>
            <strong className="font-mono text-sm text-sky-300">0.560</strong>
          </div>
        </div>

        <div className="space-y-2.5 border-b border-white/10 px-4 py-3 text-xs">
          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[10px] uppercase text-slate-400">District</span>
              <select
                aria-label="Filter by district"
                value={districtFilter}
                onChange={(e) => setDistrictFilter(e.target.value)}
                className="mt-1 w-full rounded border border-white/10 bg-canvas px-2 py-1.5 text-xs text-slate-100"
              >
                <option value="ALL">All / unknown</option>
                {districts.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </label>
            <label className="block">
              <span className="text-[10px] uppercase text-slate-400">Kiln class</span>
              <select
                aria-label="Filter by kiln class"
                value={classFilter}
                onChange={(e) => setClassFilter(e.target.value)}
                className="mt-1 w-full rounded border border-white/10 bg-canvas px-2 py-1.5 text-xs text-slate-100"
              >
                <option value="ALL">All classes</option>
                <option value="Zigzag">Zigzag</option>
                <option value="FCBK">FCBK</option>
                <option value="CFCBK">CFCBK</option>
              </select>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="text-[10px] uppercase text-slate-400">Assessment state</span>
              <select
                aria-label="Filter by assessment state"
                value={stateFilter}
                onChange={(e) => setStateFilter(e.target.value)}
                className="mt-1 w-full rounded border border-white/10 bg-canvas px-2 py-1.5 text-xs text-slate-100"
              >
                <option value="ALL">All 5 states</option>
                <option value="Potential proximity concern">Potential proximity concern</option>
                <option value="Data insufficient for assessment">Data insufficient</option>
                <option value="No proximity concern identified">No concern identified</option>
                <option value="Human verified">Human verified</option>
                <option value="Human rejected">Human rejected</option>
              </select>
            </label>
            <label className="block">
              <span className="text-[10px] uppercase text-slate-400 tabular-nums">
                Min conf: {minConf.toFixed(2)}
              </span>
              <input
                aria-label="Minimum detection confidence"
                type="range"
                min={0}
                max={0.95}
                step={0.05}
                value={minConf}
                onChange={(e) => setMinConf(parseFloat(e.target.value))}
                className="mt-2.5 w-full accent-amber-500"
              />
            </label>
          </div>

          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-300">
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={showBuffers} onChange={(e) => setShowBuffers(e.target.checked)} />
              <span>Buffers</span>
            </label>
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={showSchools} onChange={(e) => setShowSchools(e.target.checked)} />
              <span>Schools</span>
            </label>
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={showBuildings} onChange={(e) => setShowBuildings(e.target.checked)} />
              <span>Habitation</span>
            </label>
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={showRoads} onChange={(e) => setShowRoads(e.target.checked)} />
              <span>Roads</span>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <label className="flex cursor-pointer items-center justify-center gap-1 rounded bg-amber-600 px-2 py-1.5 font-medium text-white hover:bg-amber-500">
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Infer GeoTIFF</span>
              <input type="file" accept=".tif,.tiff" hidden onChange={handleGeoTiffUpload} />
            </label>
            <label className="flex cursor-pointer items-center justify-center gap-1 rounded border border-white/15 bg-white/5 px-2 py-1.5 font-medium text-slate-200 hover:bg-white/10">
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Screen GeoJSON</span>
              <input type="file" accept=".json,.geojson" hidden onChange={handleGeoJsonUpload} />
            </label>
          </div>

          <div className="grid grid-cols-3 gap-1.5 text-[11px]">
            <a
              href={buildExportUrl("geojson")}
              className="flex items-center justify-center gap-1 rounded border border-white/10 bg-white/[0.03] py-1 text-slate-200 hover:bg-white/10"
            >
              <Download className="h-3 w-3" aria-hidden="true" /> GeoJSON
            </a>
            <a
              href={buildExportUrl("csv")}
              className="flex items-center justify-center gap-1 rounded border border-white/10 bg-white/[0.03] py-1 text-slate-200 hover:bg-white/10"
            >
              <Download className="h-3 w-3" aria-hidden="true" /> CSV
            </a>
            <a
              href={buildExportUrl("gpkg")}
              className="flex items-center justify-center gap-1 rounded border border-white/10 bg-white/[0.03] py-1 text-slate-200 hover:bg-white/10"
            >
              <Download className="h-3 w-3" aria-hidden="true" /> GPKG
            </a>
          </div>
          {feedback && (
            <p role="status" className="text-[11px] text-sky-300">
              {feedback}
            </p>
          )}
        </div>

        <div className="flex-1 overflow-y-auto px-3 py-2">
          <ul className="space-y-1.5">
            {filteredFeatures.map((feat) => {
              const kid = feat.properties.kiln_id || feat.id || "kiln";
              const isSelected = kid === selectedKilnId;
              return (
                <li key={kid}>
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedKilnId(kid);
                      setActiveTab("map");
                    }}
                    className={`w-full rounded-md border px-2.5 py-2 text-left text-xs transition-colors ${
                      isSelected
                        ? "border-amber-400/70 bg-amber-500/10"
                        : "border-white/5 bg-white/[0.02] hover:border-white/15 hover:bg-white/[0.04]"
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono">
                      <span className="font-semibold text-slate-100">{kid}</span>
                      <span className="text-amber-300 tabular-nums">
                        {feat.properties.class_name} · {(feat.properties.confidence ?? 0).toFixed(2)}
                      </span>
                    </div>
                    <p className="mt-0.5 truncate text-[11px] text-slate-400">
                      {feat.properties.assessment_state || feat.properties.compliance_status}
                    </p>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>

        <footer className="border-t border-white/10 px-4 py-2 text-[10px] text-slate-400">
          Reference proxies: © OpenStreetMap contributors (ODbL) · geoBoundaries India 2011
        </footer>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <nav
          aria-label="Workspace views"
          className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 bg-panel px-4 py-2"
        >
          <div className="flex gap-1" role="tablist">
            {(
              [
                ["map", "Siting Map"],
                ["analytics", "Analytics & Benchmarks"],
                ["validation", "Validation Overlays"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={activeTab === id}
                onClick={() => setActiveTab(id)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium ${
                  activeTab === id
                    ? "bg-white/10 text-white"
                    : "text-slate-400 hover:bg-white/5 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {activeTab === "map" && (
            <div className="flex items-center gap-2 text-xs">
              <button
                type="button"
                onClick={() => setColorBy((c) => (c === "status" ? "class" : "status"))}
                className="flex items-center gap-1 rounded border border-white/10 bg-white/5 px-2.5 py-1 text-slate-200 hover:bg-white/10"
              >
                <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                Color: {colorBy === "status" ? "Assessment State" : "Kiln Class"}
              </button>
              <button
                type="button"
                onClick={() => setBasemap((b) => (b === "osm" ? "satellite" : "osm"))}
                className="flex items-center gap-1 rounded border border-white/10 bg-white/5 px-2.5 py-1 text-slate-200 hover:bg-white/10"
              >
                <MapPin className="h-3.5 w-3.5" aria-hidden="true" />
                Basemap: {basemap === "osm" ? "OSM Streets" : "Satellite"}
              </button>
            </div>
          )}
        </nav>

        <div className="flex min-h-0 flex-1 overflow-hidden">
          <main className="relative min-w-0 flex-1">
            {activeTab === "map" && (
              <MapWorkspace
                features={filteredFeatures}
                receptors={receptors}
                boundary={boundary}
                selectedKilnId={selectedKilnId}
                showBuffers={showBuffers}
                showSchools={showSchools}
                showBuildings={showBuildings}
                showRoads={showRoads}
                colorBy={colorBy}
                basemap={basemap}
                onSelectKiln={(f) => setSelectedKilnId(f.properties.kiln_id || f.id || null)}
              />
            )}
            {activeTab === "analytics" && <AnalyticsPanel report={report} />}
            {activeTab === "validation" && (
              <div className="h-full overflow-y-auto p-6">
                <h2 className="text-sm font-semibold text-slate-100">
                  Held-Out Validation Overlays (`baseline_256_seed42`, CPU conf &ge; 0.25)
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Green: SentinelKilnDB reference annotations. Red: predicted OBBs.
                </p>
                <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  {(valPreview?.samples || []).map((s) => (
                    <figure key={s.filename} className="overflow-hidden rounded-lg border border-white/10 bg-panel">
                      <img
                        src={`/api/val-preview/image/${encodeURIComponent(s.filename)}`}
                        alt={`${s.tile_name} validation overlay`}
                        loading="lazy"
                        className="aspect-square w-full object-cover"
                      />
                      <figcaption className="flex justify-between px-3 py-2 font-mono text-[11px] text-slate-300">
                        <span>{s.state_iso}</span>
                        <span>
                          GT {s.gt_boxes} / Pred {s.pred_boxes}
                        </span>
                      </figcaption>
                    </figure>
                  ))}
                </div>
              </div>
            )}
          </main>

          {selectedKiln && activeTab === "map" && (
            <KilnDetailDrawer
              kiln={selectedKiln}
              onClose={() => setSelectedKilnId(null)}
              onVerified={handleVerifiedFeature}
            />
          )}
        </div>
      </div>
    </div>
  );
}
export default App;
