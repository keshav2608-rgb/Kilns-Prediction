import { useEffect, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type { KilnFeature, ReceptorsCollection } from "../types";

interface MapWorkspaceProps {
  features: KilnFeature[];
  receptors: ReceptorsCollection | null;
  boundary: Record<string, unknown> | null;
  selectedKilnId: string | null;
  showBuffers: boolean;
  showSchools: boolean;
  showBuildings: boolean;
  showRoads: boolean;
  colorBy: "status" | "class";
  basemap: "osm" | "satellite";
  onSelectKiln: (feature: KilnFeature) => void;
}

function approxRingPolygon(lon: number, lat: number, radiusM: number, steps = 48): number[][][] {
  const latRad = (lat * Math.PI) / 180;
  const dLat = radiusM / 111132.92;
  const dLon = radiusM / (111319.49 * Math.max(Math.cos(latRad), 0.1));
  const ring: number[][] = [];
  for (let i = 0; i <= steps; i++) {
    const theta = (2 * Math.PI * i) / steps;
    ring.push([lon + dLon * Math.cos(theta), lat + dLat * Math.sin(theta)]);
  }
  return [ring];
}

function featureCentroid(f: KilnFeature): [number, number] {
  if (typeof f.properties.centroid_lon === "number" && typeof f.properties.centroid_lat === "number") {
    return [f.properties.centroid_lon, f.properties.centroid_lat];
  }
  const ring = f.geometry.coordinates[0] || [];
  const pts = ring.slice(0, -1);
  if (!pts.length) return [77.12, 28.72];
  return [
    pts.reduce((s, p) => s + p[0], 0) / pts.length,
    pts.reduce((s, p) => s + p[1], 0) / pts.length,
  ];
}

export function MapWorkspace({
  features,
  receptors,
  boundary,
  selectedKilnId,
  showBuffers,
  showSchools,
  showBuildings,
  showRoads,
  colorBy,
  basemap,
  onSelectKiln,
}: MapWorkspaceProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const [mapReady, setMapReady] = useState(false);
  const [webglError, setWebglError] = useState(false);
  const onSelectRef = useRef(onSelectKiln);
  onSelectRef.current = onSelectKiln;

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    try {
      const map = new maplibregl.Map({
        container: containerRef.current,
        center: [77.12, 28.72],
        zoom: 10,
        attributionControl: false,
        style: {
          version: 8,
          sources: {
            osm: {
              type: "raster",
              tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
              tileSize: 256,
              attribution: "© OpenStreetMap contributors (ODbL)",
            },
            esri: {
              type: "raster",
              tiles: [
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
              ],
              tileSize: 256,
              attribution: "Tiles © Esri",
            },
          },
          layers: [
            { id: "basemap-osm", type: "raster", source: "osm" },
            {
              id: "basemap-sat",
              type: "raster",
              source: "esri",
              layout: { visibility: basemap === "satellite" ? "visible" : "none" },
            },
          ],
        },
      });

      map.addControl(new maplibregl.NavigationControl(), "top-right");
      map.on("load", () => {
        map.addSource("boundary", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        map.addLayer({
          id: "boundary-fill",
          type: "fill",
          source: "boundary",
          paint: { "fill-color": "#38bdf8", "fill-opacity": 0.05 },
        });
        map.addLayer({
          id: "boundary-line",
          type: "line",
          source: "boundary",
          paint: { "line-color": "#38bdf8", "line-width": 2, "line-dasharray": [4, 3] },
        });

        map.addSource("buffers", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        map.addLayer({
          id: "buffers-line",
          type: "line",
          source: "buffers",
          paint: {
            "line-color": ["match", ["get", "radius"], 800, "#ef4444", "#f59e0b"],
            "line-width": 1.2,
            "line-dasharray": [3, 3],
            "line-opacity": 0.75,
          },
        });

        map.addSource("receptors-roads", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        map.addLayer({
          id: "roads-line",
          type: "line",
          source: "receptors-roads",
          paint: { "line-color": "#94a3b8", "line-width": 1.5, "line-opacity": 0.75 },
        });

        map.addSource("receptors-sites", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        map.addLayer({
          id: "receptors-poly",
          type: "fill",
          source: "receptors-sites",
          filter: ["==", ["geometry-type"], "Polygon"],
          paint: { "fill-color": "#f59e0b", "fill-opacity": 0.25 },
        });
        map.addLayer({
          id: "receptors-points",
          type: "circle",
          source: "receptors-sites",
          paint: {
            "circle-radius": 5,
            "circle-color": [
              "match",
              ["get", "category"],
              "sensitive_receptor",
              "#c084fc",
              "#f59e0b",
            ],
            "circle-stroke-width": 1.5,
            "circle-stroke-color": "#0b0f17",
          },
        });

        map.addSource("kilns", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        map.addLayer({
          id: "kilns-fill",
          type: "fill",
          source: "kilns",
          paint: { "fill-opacity": 0.55 },
        });
        map.addLayer({
          id: "kilns-outline",
          type: "line",
          source: "kilns",
          paint: {
            "line-color": ["case", ["==", ["get", "is_selected"], true], "#ffffff", "#e2e8f0"],
            "line-width": ["case", ["==", ["get", "is_selected"], true], 3, 1.4],
          },
        });

        map.on("click", "kilns-fill", (e) => {
          const clicked = e.features?.[0];
          const kid = clicked?.properties?.kiln_id;
          if (!kid) return;
          const match = features.find((f) => (f.properties.kiln_id || f.id) === kid);
          if (match) onSelectRef.current(match);
        });
        map.on("mouseenter", "kilns-fill", () => {
          map.getCanvas().style.cursor = "pointer";
        });
        map.on("mouseleave", "kilns-fill", () => {
          map.getCanvas().style.cursor = "";
        });

        setMapReady(true);
      });

      mapRef.current = map;
      return () => {
        map.remove();
        mapRef.current = null;
      };
    } catch {
      setWebglError(true);
    }
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    map.setLayoutProperty("basemap-osm", "visibility", basemap === "osm" ? "visible" : "none");
    map.setLayoutProperty("basemap-sat", "visibility", basemap === "satellite" ? "visible" : "none");
  }, [basemap, mapReady]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || !boundary) return;
    const src = map.getSource("boundary") as maplibregl.GeoJSONSource | undefined;
    src?.setData(boundary as unknown as GeoJSON.GeoJSON);
  }, [boundary, mapReady]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    const kilnData: GeoJSON.FeatureCollection = {
      type: "FeatureCollection",
      features: features.map((f) => ({
        type: "Feature",
        geometry: f.geometry as GeoJSON.Polygon,
        properties: {
          ...f.properties,
          is_selected: (f.properties.kiln_id || f.id) === selectedKilnId,
        },
      })),
    };
    (map.getSource("kilns") as maplibregl.GeoJSONSource | undefined)?.setData(kilnData);

    const fillColorExpr =
      colorBy === "class"
        ? [
            "match",
            ["get", "class_name"],
            "Zigzag",
            "#38bdf8",
            "FCBK",
            "#f59e0b",
            "CFCBK",
            "#f43f5e",
            "#94a3b8",
          ]
        : [
            "match",
            ["get", "assessment_state"],
            "Potential proximity concern",
            "#ef4444",
            "Human verified",
            "#f97316",
            "Human rejected",
            "#64748b",
            "Data insufficient for assessment",
            "#eab308",
            "#10b981",
          ];
    map.setPaintProperty("kilns-fill", "fill-color", fillColorExpr);

    const bufferFeats: GeoJSON.Feature[] = [];
    if (showBuffers) {
      for (const f of features) {
        const [lon, lat] = featureCentroid(f);
        bufferFeats.push(
          { type: "Feature", properties: { radius: 800 }, geometry: { type: "Polygon", coordinates: approxRingPolygon(lon, lat, 800) } },
          { type: "Feature", properties: { radius: 1000 }, geometry: { type: "Polygon", coordinates: approxRingPolygon(lon, lat, 1000) } }
        );
      }
    }
    (map.getSource("buffers") as maplibregl.GeoJSONSource | undefined)?.setData({
      type: "FeatureCollection",
      features: bufferFeats,
    });
  }, [features, selectedKilnId, showBuffers, colorBy, mapReady]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const allRecs = receptors?.features || [];
    const sites = allRecs.filter((r) => {
      const cat = r.properties?.category || "";
      if (cat === "road_network") return false;
      if (cat === "sensitive_receptor") return showSchools;
      return showBuildings;
    });
    const roads = showRoads ? allRecs.filter((r) => r.properties?.category === "road_network") : [];
    (map.getSource("receptors-sites") as maplibregl.GeoJSONSource | undefined)?.setData({
      type: "FeatureCollection",
      features: sites as unknown as GeoJSON.Feature[],
    });
    (map.getSource("receptors-roads") as maplibregl.GeoJSONSource | undefined)?.setData({
      type: "FeatureCollection",
      features: roads as unknown as GeoJSON.Feature[],
    });
  }, [receptors, showSchools, showBuildings, showRoads, mapReady]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || !features.length) return;
    const target = features.find((f) => (f.properties.kiln_id || f.id) === selectedKilnId);
    if (target) {
      const [lon, lat] = featureCentroid(target);
      map.flyTo({ center: [lon, lat], zoom: 14, duration: 350 });
    }
  }, [selectedKilnId, features, mapReady]);

  if (webglError) {
    return (
      <div
        role="region"
        aria-label="Map canvas fallback"
        className="flex h-full items-center justify-center bg-canvas p-6 text-center text-sm text-slate-300"
      >
        <div className="max-w-md rounded-lg border border-white/10 bg-panel p-5">
          <p className="font-semibold text-slate-100">Interactive MapLibre WebGL canvas unavailable</p>
          <p className="mt-2 text-xs text-slate-400">
            Select any detection from the candidate queue on the left to inspect geometry, nearby receptors,
            uncertainty axes, and human verification controls.
          </p>
        </div>
      </div>
    );
  }

  return <div ref={containerRef} className="h-full w-full" aria-label="Interactive Delhi NCT MapLibre canvas" />;
}
