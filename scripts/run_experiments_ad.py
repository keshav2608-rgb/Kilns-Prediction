"""Run Experiment A (counterfactual OSM/localisation sensitivity) & Experiment D smoke demo."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.uncertainty import run_experiment_a_sensitivity  # noqa: E402


def main():
    live_path = ROOT / "artifacts" / "live_demo" / "screened_detections.geojson"
    if not live_path.is_file():
        raise FileNotFoundError(f"Missing live detections fixture: {live_path}")

    detections = json.loads(live_path.read_text(encoding="utf-8"))
    # Construct controlled counterfactual receptor scenarios around candidate centroids:
    # 1) empty_osm: simulates missing OSM data (matches the empty cached receptor file)
    # 2) shifted_habitation_proxy: places an illustrative habitation proxy 792 m (within ±15 m of 800 m)
    #    from the first outside-Delhi candidate to measure boundary-flip & OSM-completeness impact.
    outside = [f for f in detections["features"] if not f["properties"].get("inside_delhi_nct_research_boundary")]
    target = outside[0] if outside else detections["features"][0]
    ring = target["geometry"]["coordinates"][0]
    cx = sum(p[0] for p in ring[:-1]) / max(len(ring) - 1, 1)
    cy = sum(p[1] for p in ring[:-1]) / max(len(ring) - 1, 1)

    scenarios = {
        "empty_osm": {"type": "FeatureCollection", "features": []},
        "illustrative_792m_proxy": {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "counterfactual-hab-792m",
                    "geometry": {"type": "Point", "coordinates": [round(cx + 0.0082, 6), round(cy, 6)]},
                    "properties": {"category": "habitation_proxy", "name": "Counterfactual Proxy (~792m)"},
                }
            ],
        },
    }
    report = run_experiment_a_sensitivity(detections, scenarios, sigma_m=15.0)
    out = ROOT / "artifacts" / "experiments" / "experiment_a_uncertainty.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Experiment A report: {out} (outcome flips: {report['outcome_flips_count']})")


if __name__ == "__main__":
    main()
