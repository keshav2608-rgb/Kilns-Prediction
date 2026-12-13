"""Screen kiln GeoJSON detections against Delhi NCT / MoEFCC G.S.R. 143(E) rules."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.receptors import load_receptors_geojson
from kiln_monitor.rules import load_rules
from kiln_monitor.screening import screen_detections


def main():
    parser = argparse.ArgumentParser(description="Screen kiln GeoJSON for potential siting violations")
    parser.add_argument("--detections", required=True, help="Input detections GeoJSON path")
    parser.add_argument("--receptors", default=None, help="Optional OSM receptors GeoJSON path")
    parser.add_argument("--rules", default=None, help="Optional rules JSON path")
    parser.add_argument("--output", required=True, help="Output screened GeoJSON path")
    args = parser.parse_args()

    detections = json.loads(Path(args.detections).read_text(encoding="utf-8"))
    receptors = load_receptors_geojson(args.receptors) if args.receptors else None
    rules = load_rules(args.rules) if args.rules else load_rules()

    screened = screen_detections(detections, receptors_geojson=receptors, rules_config=rules)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(screened, indent=2), encoding="utf-8")
    meta = screened["metadata"]
    print(
        f"Screened {meta['total_detections']} detections "
        f"(flagged={meta['flagged_potential_violations']}, method={meta['measurement_method']}) -> {out}"
    )


if __name__ == "__main__":
    main()
