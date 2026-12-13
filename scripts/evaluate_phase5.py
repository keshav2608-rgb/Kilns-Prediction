"""Run Phase 5 geographic generalisation and leakage evaluation locally."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.geo_eval import build_phase5_report


def main():
    out_path = ROOT / "artifacts" / "phase5" / "geo_eval_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = build_phase5_report(
        manifest_path=ROOT / "artifacts" / "spatial_v2" / "split_manifest.csv",
        dataset_zip_path=ROOT / "artifacts" / "baseline" / "dataset.zip",
        audit_path=ROOT / "artifacts" / "audit" / "audit.json",
        baseline_val_path=ROOT / "artifacts" / "baseline_review" / "validation_metrics_from_notebook.json",
        baseline_regional_path=ROOT / "artifacts" / "baseline_review" / "regional_validation_metrics_from_notebook.json",
        phase4_path=ROOT / "artifacts" / "phase4_review" / "augmentation_v1_from_notebook.json",
    )
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("Leakage guards passed:", report["split_v2_leakage_verification"]["passed"])
    print(
        "Min distances (m):",
        report["split_v2_leakage_verification"]["min_candidate_centre_distance_m"],
    )


if __name__ == "__main__":
    main()
