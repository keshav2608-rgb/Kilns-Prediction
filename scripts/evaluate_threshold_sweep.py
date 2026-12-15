"""Run confidence-threshold sweep & Rotated-IoU error analysis on the 2,719 dev validation tiles (never Bihar)."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.inference import UltralyticsObbPredictor  # noqa: E402
from kiln_monitor.model_eval import evaluate_predictions_at_thresholds, parse_yolo_obb_line  # noqa: E402

EXPECTED_SHA256 = "4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=str(ROOT / "artifacts" / "baseline" / "dataset.zip"))
    parser.add_argument("--weights", default=str(ROOT / "artifacts" / "models" / "baseline_256_seed42_best.pt"))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "phase5" / "threshold_sweep_dev.json"))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing; 0 runs all 2,719 val tiles.")
    args = parser.parse_args()

    predictor = UltralyticsObbPredictor(
        weights_path=args.weights,
        expected_sha256=EXPECTED_SHA256,
        imgsz=256,
        conf=0.10,
        iou=0.70,
        device="cpu",
    )

    samples = []
    start = time.perf_counter()
    with zipfile.ZipFile(args.archive) as zf:
        index_text = zf.read("development_index.csv").decode("utf-8")
        val_rows = [r for r in csv.DictReader(io.StringIO(index_text)) if r["partition"] == "val"]
        if args.limit > 0:
            val_rows = val_rows[: args.limit]
        for row in val_rows:
            img_name = row["image_name"]
            if row["state_iso"] == "IN-BR":
                raise RuntimeError("Refusing to evaluate Bihar in development sweep")
            png_bytes = zf.read(f"images/val/{img_name}")
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Failed to decode {img_name}")
            rgb = bgr[:, :, ::-1]
            lbl_name = f"labels/val/{Path(img_name).stem}.txt"
            lbl_text = zf.read(lbl_name).decode("utf-8") if lbl_name in zf.namelist() else ""
            gts = [parse_yolo_obb_line(ln) for ln in lbl_text.splitlines() if ln.strip()]
            preds = predictor(rgb)
            samples.append(
                {
                    "image_name": img_name,
                    "state_iso": row["state_iso"],
                    "ground_truth": gts,
                    "predictions": preds,
                }
            )
    elapsed = time.perf_counter() - start
    sweep = evaluate_predictions_at_thresholds(
        samples,
        thresholds=(0.10, 0.20, 0.25, 0.35, 0.50, 0.65),
        iou_threshold=0.50,
    )
    best_conf = max(sweep.items(), key=lambda kv: kv[1]["f1"])[0]
    report = {
        "model": "baseline_256_seed42",
        "weights_sha256": EXPECTED_SHA256,
        "scope": "held_out_dev_val (IN-GJ + IN-HR; sealed IN-BR untouched)",
        "tiles_evaluated": len(samples),
        "iou_match_threshold": 0.50,
        "cpu_eval_seconds": round(elapsed, 2),
        "ms_per_tile_end_to_end": round((elapsed * 1000.0) / max(len(samples), 1), 2),
        "best_f1_confidence": float(best_conf),
        "thresholds": sweep,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out} ({len(samples)} tiles in {elapsed:.1f}s; best F1 at conf={best_conf}: {sweep[best_conf]['f1']})")


if __name__ == "__main__":
    main()
