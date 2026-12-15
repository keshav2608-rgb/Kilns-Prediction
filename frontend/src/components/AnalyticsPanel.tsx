import type { ReportPayload } from "../types";

interface AnalyticsPanelProps {
  report: ReportPayload | null;
}

export function AnalyticsPanel({ report }: AnalyticsPanelProps) {
  if (!report) {
    return <p className="p-6 text-sm text-slate-400">Loading compliance and model evaluation telemetry...</p>;
  }

  const classEntries = Object.entries(report.by_class);
  const stateEntries = Object.entries(report.by_assessment_state);
  const total = Math.max(report.total_detections, 1);

  const sweepRows = Object.entries(report.threshold_sweep?.thresholds || {});
  const regional = report.benchmark_summary?.baseline_generalisation?.regional_val || {};
  const bihar = report.benchmark_summary?.final_test;

  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="mx-auto max-w-5xl space-y-6">
        <div className="grid gap-4 md:grid-cols-2">
          <section className="rounded-lg border border-white/10 bg-panel p-4">
            <h2 className="text-sm font-semibold text-slate-100">Active Layer — Kiln Class Distribution</h2>
            <div className="mt-3 space-y-2.5 text-xs">
              {classEntries.map(([name, count]) => {
                const pct = Math.round((count / total) * 100);
                return (
                  <div key={name}>
                    <div className="mb-1 flex justify-between tabular-nums">
                      <span className="text-slate-300">{name}</span>
                      <span className="font-mono text-slate-200">
                        {count} ({pct}%)
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded bg-white/5">
                      <div className="h-full bg-amber-500" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          <section className="rounded-lg border border-white/10 bg-panel p-4">
            <h2 className="text-sm font-semibold text-slate-100">Active Layer — 5-State Assessment Breakdown</h2>
            <div className="mt-3 space-y-2.5 text-xs">
              {stateEntries.map(([state, count]) => {
                const pct = Math.round((count / total) * 100);
                return (
                  <div key={state}>
                    <div className="mb-1 flex justify-between tabular-nums">
                      <span className="text-slate-300">{state}</span>
                      <span className="font-mono text-slate-200">
                        {count} ({pct}%)
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded bg-white/5">
                      <div className="h-full bg-sky-400" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        <section className="rounded-lg border border-white/10 bg-panel p-4">
          <h2 className="text-sm font-semibold text-slate-100">
            Measured Geographic Generalisation (YOLO11n-OBB Baseline `baseline_256_seed42`)
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Fitted-rectangle AP on SentinelKilnDB leakage-guarded splits (2,500 m separation).
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="border-b border-white/10 text-slate-400">
                <tr>
                  <th className="py-2">Partition / State</th>
                  <th className="py-2 text-right">Tiles</th>
                  <th className="py-2 text-right">Precision</th>
                  <th className="py-2 text-right">Recall</th>
                  <th className="py-2 text-right">AP50</th>
                  <th className="py-2 text-right">AP50–95</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 font-mono text-slate-200">
                {Object.entries(regional).map(([state, info]) => (
                  <tr key={state}>
                    <td className="py-2 font-sans text-slate-100">{state} (dev val)</td>
                    <td className="py-2 text-right">{info.images ?? "—"}</td>
                    <td className="py-2 text-right">{info.raw_metrics?.["metrics/precision(B)"]?.toFixed(4) ?? "—"}</td>
                    <td className="py-2 text-right">{info.raw_metrics?.["metrics/recall(B)"]?.toFixed(4) ?? "—"}</td>
                    <td className="py-2 text-right">{info.raw_metrics?.["metrics/mAP50(B)"]?.toFixed(4) ?? "—"}</td>
                    <td className="py-2 text-right">{info.raw_metrics?.["metrics/mAP50-95(B)"]?.toFixed(4) ?? "—"}</td>
                  </tr>
                ))}
                {bihar && (
                  <tr className="bg-white/[0.02]">
                    <td className="py-2 font-sans text-amber-300">IN-BR (frozen final test)</td>
                    <td className="py-2 text-right">{bihar.tiles_evaluated ?? 1363}</td>
                    <td className="py-2 text-right">{bihar.raw_metrics?.["metrics/precision(B)"]?.toFixed(4) ?? "—"}</td>
                    <td className="py-2 text-right">{bihar.raw_metrics?.["metrics/recall(B)"]?.toFixed(4) ?? "—"}</td>
                    <td className="py-2 text-right">{bihar.raw_metrics?.["metrics/mAP50(B)"]?.toFixed(4) ?? "—"}</td>
                    <td className="py-2 text-right">{bihar.raw_metrics?.["metrics/mAP50-95(B)"]?.toFixed(4) ?? "—"}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {sweepRows.length > 0 && (
          <section className="rounded-lg border border-white/10 bg-panel p-4">
            <h2 className="text-sm font-semibold text-slate-100">
              Dev Confidence-Threshold Sweep (2,719 tiles · Peak F1 at conf = {report.threshold_sweep?.best_f1_confidence})
            </h2>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums">
                <thead className="border-b border-white/10 text-slate-400">
                  <tr>
                    <th className="py-2">Confidence Cutoff</th>
                    <th className="py-2 text-right">Precision</th>
                    <th className="py-2 text-right">Recall</th>
                    <th className="py-2 text-right">F1 Score</th>
                    <th className="py-2 text-right">Gujarat Neg-Tile FP Rate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 font-mono text-slate-200">
                  {sweepRows.map(([conf, vals]) => (
                    <tr key={conf}>
                      <td className="py-2">{conf}</td>
                      <td className="py-2 text-right">{vals.precision.toFixed(4)}</td>
                      <td className="py-2 text-right">{vals.recall.toFixed(4)}</td>
                      <td className="py-2 text-right text-sky-300">{vals.f1.toFixed(4)}</td>
                      <td className="py-2 text-right">
                        {vals.negative_tile_unmatched_rate !== undefined
                          ? `${(vals.negative_tile_unmatched_rate * 100).toFixed(2)}%`
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
