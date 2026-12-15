import type {
  NearbyReceptorItem,
  ReceptorsCollection,
  ReportPayload,
  RulesConfig,
  ScreenedCollection,
  ValPreviewPayload,
  VerificationDecision,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let message = `Request failed (${resp.status})`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (err.detail) message = err.detail;
    } catch {
      // Ignore JSON decode errors on non-JSON responses.
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

export function fetchFixture() {
  return jsonFetch<{ mode: string; screened: ScreenedCollection; receptors: ReceptorsCollection | null }>(
    "/api/fixture"
  );
}

export function fetchBoundary() {
  return jsonFetch<Record<string, unknown>>("/api/boundary");
}

export function fetchRules() {
  return jsonFetch<RulesConfig>("/api/rules");
}

export function fetchReport() {
  return jsonFetch<ReportPayload>("/api/report");
}

export function fetchValPreview() {
  return jsonFetch<ValPreviewPayload>("/api/val-preview");
}

export function fetchNearbyReceptors(kilnId: string, radiusM = 5000) {
  return jsonFetch<{ kiln_id: string; count: number; receptors: NearbyReceptorItem[] }>(
    `/api/kilns/${encodeURIComponent(kilnId)}/receptors?radius_m=${radiusM}`
  );
}

export function submitVerification(kilnId: string, decision: VerificationDecision, reviewer: string, notes: string) {
  return jsonFetch<{ verification: Record<string, unknown>; feature: ScreenedCollection["features"][number] }>(
    `/api/kilns/${encodeURIComponent(kilnId)}/verify`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision, reviewer, notes }),
    }
  );
}

export function screenGeoJsonPayload(payload: unknown) {
  return jsonFetch<ScreenedCollection>("/api/screen", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function inferGeoTiffFile(file: File, conf = 0.25) {
  return jsonFetch<ScreenedCollection>(
    `/api/infer-geotiff?filename=${encodeURIComponent(file.name)}&conf=${conf}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    }
  );
}
