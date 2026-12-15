import { useEffect, useState } from "react";
import { CheckCircle2, HelpCircle, ShieldAlert, X, XCircle } from "lucide-react";
import { fetchNearbyReceptors, submitVerification } from "../api";
import type { KilnFeature, NearbyReceptorItem, VerificationDecision } from "../types";

interface KilnDetailDrawerProps {
  kiln: KilnFeature;
  onClose: () => void;
  onVerified: (updated: KilnFeature) => void;
}

export function KilnDetailDrawer({ kiln, onClose, onVerified }: KilnDetailDrawerProps) {
  const p = kiln.properties;
  const kid = p.kiln_id || kiln.id || "unknown";
  const [nearby, setNearby] = useState<NearbyReceptorItem[]>([]);
  const [reviewer, setReviewer] = useState("keshav");
  const [notes, setNotes] = useState(p.human_notes || "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setError(null);
    setNotes(p.human_notes || "");
    fetchNearbyReceptors(kid)
      .then((res) => {
        if (active) setNearby(res.receptors);
      })
      .catch(() => {
        if (active) setNearby([]);
      });
    return () => {
      active = false;
    };
  }, [kid, p.human_notes]);

  async function handleVerify(decision: VerificationDecision) {
    setSaving(true);
    setError(null);
    try {
      const res = await submitVerification(kid, decision, reviewer.trim() || "analyst", notes.trim());
      onVerified(res.feature);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save verification");
    } finally {
      setSaving(false);
    }
  }

  const rel = p.uncertainty_breakdown;

  return (
    <aside
      aria-label={`Inspection details for ${kid}`}
      className="flex h-full w-full flex-col border-l border-white/10 bg-panel md:w-[390px]"
    >
      <div className="flex items-start justify-between border-b border-white/10 px-4 py-3">
        <div>
          <p className="font-mono text-xs uppercase tracking-wider text-amber-400">{p.class_name}</p>
          <h2 className="text-base font-semibold text-slate-100">{kid}</h2>
          <p className="text-xs text-slate-400">{p.jurisdiction_match}</p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close inspection panel"
          className="rounded-md p-1.5 text-slate-400 hover:bg-white/5 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
        <div className="rounded-lg border border-white/10 bg-white/[0.03] p-3">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Assessment state</span>
            <span className="font-semibold text-slate-100">{p.assessment_state || "Unclassified"}</span>
          </div>
          <p className="mt-1.5 font-medium text-rose-300">{p.compliance_status}</p>
        </div>

        <section aria-label="Measured spatial evidence">
          <h3 className="mb-2 font-semibold uppercase tracking-wide text-slate-400">
            Measured distances ({p.measurement_method || "EPSG:32643"})
          </h3>
          <dl className="grid grid-cols-2 gap-2 rounded-lg border border-white/10 bg-white/[0.02] p-3 tabular-nums">
            <dt className="text-slate-400">Habitation / orchard</dt>
            <dd className="text-right font-mono text-slate-100">
              {p.nearest_habitation_or_orchard ? `${p.nearest_habitation_or_orchard.distance_m} m` : "Missing OSM"}
            </dd>
            <dt className="text-slate-400">Nearest school / clinic</dt>
            <dd className="text-right font-mono text-slate-100">
              {p.nearest_sensitive_location ? `${p.nearest_sensitive_location.distance_m} m` : "None in layer"}
            </dd>
            <dt className="text-slate-400">Nearest building proxy</dt>
            <dd className="text-right font-mono text-slate-100">
              {p.nearest_residential_building ? `${p.nearest_residential_building.distance_m} m` : "None in layer"}
            </dd>
            <dt className="text-slate-400">Nearest road</dt>
            <dd className="text-right font-mono text-slate-100">
              {p.nearest_road ? `${p.nearest_road.distance_m} m` : "None in layer"}
            </dd>
            <dt className="text-slate-400">Nearest kiln</dt>
            <dd className="text-right font-mono text-slate-100">
              {p.nearest_detected_kiln ? `${p.nearest_detected_kiln.distance_m} m` : "Isolated"}
            </dd>
          </dl>
        </section>

        {rel && (
          <section aria-label="Separated uncertainty assessment">
            <h3 className="mb-2 font-semibold uppercase tracking-wide text-slate-400">
              Uncertainty &amp; reliability (separated)
            </h3>
            <div className="space-y-2 rounded-lg border border-white/10 bg-white/[0.02] p-3">
              <div className="flex justify-between">
                <span className="text-slate-400">Model score (not violation prob.)</span>
                <span className="font-mono text-slate-100 tabular-nums">{rel.detection_confidence.score.toFixed(2)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">±{rel.positional_sensitivity.assumed_localisation_sigma_m} m boundary check</span>
                <span className="font-mono text-slate-100">
                  {rel.positional_sensitivity.any_borderline_threshold ? "Borderline (±15 m)" : "Outside ±15 m band"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">OSM reference layer</span>
                <span className="font-mono text-slate-100">{rel.reference_data_completeness.status}</span>
              </div>
            </div>
          </section>
        )}

        <section aria-label="Triggered rules">
          <h3 className="mb-2 font-semibold uppercase tracking-wide text-slate-400">
            Triggered checks ({p.triggered_rules.length})
          </h3>
          {p.triggered_rules.length === 0 ? (
            <p className="rounded-lg border border-white/10 bg-white/[0.02] p-3 text-slate-400">
              No configured rule triggered on available data. Missing OSM never establishes compliance.
            </p>
          ) : (
            <ul className="space-y-2">
              {p.triggered_rules.map((t) => (
                <li key={t.rule_id} className="rounded-lg border border-rose-500/30 bg-rose-950/20 p-2.5">
                  <div className="flex items-center gap-1.5 font-semibold text-rose-200">
                    <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>{t.authority}</span>
                  </div>
                  <p className="mt-1 text-slate-200">{t.reason}</p>
                  <p className="mt-1 text-[11px] text-slate-400">{t.caveat}</p>
                </li>
              ))}
            </ul>
          )}
        </section>

        {nearby.length > 0 && (
          <section aria-label="Nearby mapped receptors">
            <h3 className="mb-2 font-semibold uppercase tracking-wide text-slate-400">
              Nearby receptors (&le; 5 km)
            </h3>
            <ul className="space-y-1.5">
              {nearby.slice(0, 6).map((r) => (
                <li
                  key={r.receptor_id}
                  className="flex items-center justify-between rounded border border-white/5 bg-white/[0.02] px-2.5 py-1.5"
                >
                  <span className="truncate text-slate-200">
                    {r.name || r.category} <span className="text-slate-400">({r.category})</span>
                  </span>
                  <span className="ml-2 font-mono text-amber-300 tabular-nums">{r.distance_m} m</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        <section aria-label="Human verification workflow" className="rounded-lg border border-white/10 bg-white/[0.03] p-3">
          <h3 className="mb-2 font-semibold uppercase tracking-wide text-slate-300">Human field verification</h3>
          <div className="space-y-2">
            <label className="block">
              <span className="text-[11px] text-slate-400">Reviewer ID</span>
              <input
                type="text"
                value={reviewer}
                onChange={(e) => setReviewer(e.target.value)}
                className="mt-1 w-full rounded border border-white/10 bg-canvas px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </label>
            <label className="block">
              <span className="text-[11px] text-slate-400">Field / visual evidence notes</span>
              <textarea
                rows={2}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="e.g., Observed rectangular trench & chimney shadows; check CTO status"
                className="mt-1 w-full rounded border border-white/10 bg-canvas px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </label>
            {error && <p className="text-rose-400">{error}</p>}
            <div className="grid grid-cols-3 gap-1.5 pt-1">
              <button
                type="button"
                disabled={saving}
                onClick={() => handleVerify("Human verified")}
                className="flex items-center justify-center gap-1 rounded bg-emerald-600/20 px-2 py-2 font-medium text-emerald-300 hover:bg-emerald-600/30 disabled:opacity-50"
              >
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> Verify
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => handleVerify("Human rejected")}
                className="flex items-center justify-center gap-1 rounded bg-rose-600/20 px-2 py-2 font-medium text-rose-300 hover:bg-rose-600/30 disabled:opacity-50"
              >
                <XCircle className="h-3.5 w-3.5" aria-hidden="true" /> Reject
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => handleVerify("Pending review")}
                className="flex items-center justify-center gap-1 rounded bg-white/10 px-2 py-2 font-medium text-slate-200 hover:bg-white/15 disabled:opacity-50"
              >
                <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" /> Reset
              </button>
            </div>
          </div>
        </section>
      </div>
    </aside>
  );
}
