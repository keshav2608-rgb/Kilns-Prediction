"""Reproduce the phase 2 audit using bounded batches and train-only overlays."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from kiln_monitor.audit import audit

if __name__ == "__main__":
    result = audit(ROOT, ROOT/"artifacts/audit")
    print("Audit written to artifacts/audit/audit.json")
    for split, stats in result["splits"].items():
        print(split, stats["rows"], stats.get("valid_box_counts", "test content protected"))
