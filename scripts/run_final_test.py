"""One-shot final evaluation on the sealed Bihar (IN-BR) test partition.

Run ONLY at Phase 9 delivery after all model, preprocessing, and rule choices are frozen.
Requires ultralytics/torch installed and --confirm-final-evaluation flag.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.audit import CLASSES

EXPECTED_BASELINE_SHA256 = "4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81"


def extract_weights_from_zip(zip_path, dest_path):
    with zipfile.ZipFile(zip_path) as archive:
        data = archive.read("runs/baseline_256_seed42/weights/best.pt")
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_BASELINE_SHA256:
        raise ValueError(f"Checkpoint SHA256 mismatch: {digest} != {EXPECTED_BASELINE_SHA256}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(data)
    return dest_path


def evaluate_bihar_test(
    manifest_path,
    test_parquet_path,
    weights_path,
    output_path,
    device="cpu",
    batch=16,
):
    from ultralytics import YOLO

    if Path(output_path).exists():
        raise RuntimeError('Final-test report already exists. Preserve it; do not rerun for model selection.')
    checkpoint_digest = hashlib.sha256(Path(weights_path).read_bytes()).hexdigest()
    if checkpoint_digest != EXPECTED_BASELINE_SHA256:
        raise ValueError('Final evaluation checkpoint differs from the frozen baseline')

    with Path(manifest_path).open(newline="", encoding="utf-8") as stream:
        test_names = {
            row["image_name"]
            for row in csv.DictReader(stream)
            if row["partition"] == "test" and row["state_iso"] == "IN-BR" and row["split"] == "test"
        }
    if not test_names:
        raise ValueError("No IN-BR test rows found in split manifest")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_dir = tmp_dir / "images" / "test"
        lbl_dir = tmp_dir / "labels" / "test"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        pf = pq.ParquetFile(test_parquet_path)
        exported = 0
        class_support = Counter()
        negative_paths = []
        for batch_tbl in pf.iter_batches(batch_size=256, columns=["image_name", "image", "yolo_obb_label"]):
            for name, img_bytes, obb_lines in zip(
                batch_tbl["image_name"].to_pylist(),
                batch_tbl["image"].to_pylist(),
                batch_tbl["yolo_obb_label"].to_pylist(),
            ):
                if name not in test_names:
                    continue
                (img_dir / name).write_bytes(img_bytes)
                clean_lines = [line.strip() for line in (obb_lines or []) if line.strip()]
                (lbl_dir / f"{Path(name).stem}.txt").write_text(
                    "\n".join(clean_lines) + ("\n" if clean_lines else ""),
                    encoding="utf-8",
                )
                if not clean_lines:
                    negative_paths.append(str(img_dir / name))
                else:
                    for line in clean_lines:
                        class_support[int(line.split()[0])] += 1
                exported += 1

        if exported != len(test_names):
            raise RuntimeError(f"Expected {len(test_names)} test rows, exported {exported}")

        data_yaml = tmp_dir / "bihar_test.yaml"
        data_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(tmp_dir),
                    "train": "images/test",
                    "val": "images/test",
                    "names": CLASSES,
                }
            ),
            encoding="utf-8",
        )

        model = YOLO(str(weights_path))
        measured = model.val(
            data=str(data_yaml),
            imgsz=256,
            batch=batch,
            device=device,
            workers=0,
            plots=False,
            verbose=False,
        )

        per_class = {
            name: {"boxes": int(class_support.get(cid, 0)), "AP50": None, "AP50_95": None}
            for cid, name in CLASSES.items()
        }
        for i, cls_idx in enumerate(measured.box.ap_class_index):
            cid = int(cls_idx)
            if class_support.get(cid, 0):
                per_class[CLASSES[cid]].update(
                    AP50=float(measured.box.ap50[i]),
                    AP50_95=float(measured.box.ap[i]),
                )

        neg_summary = None
        if negative_paths:
            preds = model.predict(
                source=negative_paths,
                stream=True,
                imgsz=256,
                conf=0.25,
                iou=0.7,
                batch=batch,
                device=device,
                verbose=False,
            )
            tiles_with_preds = 0
            pred_cls = Counter()
            for p in preds:
                if p.obb is not None and len(p.obb):
                    tiles_with_preds += 1
                    pred_cls.update(int(c) for c in p.obb.cls.detach().cpu().tolist())
            neg_summary = {
                "no_label_tiles": len(negative_paths),
                "tiles_with_predictions": tiles_with_preds,
                "fraction_tiles_with_predictions": tiles_with_preds / len(negative_paths),
                "predictions_by_class": {name: pred_cls.get(cid, 0) for cid, name in CLASSES.items()},
                "confidence": 0.25,
                "nms_iou": 0.7,
            }

        report = {
            "scope": "FINAL SEALED TEST EVALUATION — Bihar (IN-BR), fitted rectangles",
            "model_id": "baseline_256_seed42",
            "checkpoint_sha256": checkpoint_digest,
            "tiles": exported,
            "raw_metrics": {k: float(v) for k, v in measured.results_dict.items()},
            "per_class": per_class,
            "negative_tile_check": neg_summary,
            "framework_speed_ms_per_image": measured.speed,
        }
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def main():
    parser = argparse.ArgumentParser(description="One-shot sealed Bihar (IN-BR) final test evaluation")
    parser.add_argument("--confirm-final-evaluation", action="store_true", required=True)
    parser.add_argument(
        "--outputs-zip",
        default=str(Path.home() / "Downloads" / "baseline_outputs.zip"),
    )
    parser.add_argument(
        "--test-parquet",
        default="data/raw/SentinelKilnDB/48242579f58fbec5b40316f9eb03aac573676f2e/test/test.parquet",
    )
    parser.add_argument("--manifest", default="artifacts/spatial_v2/split_manifest.csv")
    parser.add_argument("--output", default="artifacts/final_test/bihar_test_metrics.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    weights_path = ROOT / "artifacts" / "final_test" / "baseline_256_seed42_best.pt"
    if not weights_path.is_file():
        extract_weights_from_zip(args.outputs_zip, weights_path)
    report = evaluate_bihar_test(
        manifest_path=ROOT / args.manifest,
        test_parquet_path=ROOT / args.test_parquet,
        weights_path=weights_path,
        output_path=ROOT / args.output,
        device=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
