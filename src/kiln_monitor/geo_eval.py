"""Phase 5 geographic generalisation and leakage verification utilities."""

from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import zipfile

from .audit import CLASSES, haversine
from .spatial_split import NeighbourIndex


def _min_distance_between_sets(source_rows, target_rows, search_radius_m=50000):
    """Return minimum haversine distance (metres) between two row sets using grid search."""
    if not source_rows or not target_rows:
        return None
    grid = defaultdict(list)
    cell = 0.05
    for row in target_rows:
        lat, lon = float(row["candidate_lat"]), float(row["candidate_lon"])
        grid[(math.floor(lat / cell), math.floor(lon / cell))].append((lat, lon))

    reach = math.ceil(search_radius_m / (50000 * cell)) + 1
    best_m = None
    for row in source_rows:
        lat, lon = float(row["candidate_lat"]), float(row["candidate_lon"])
        cx, cy = math.floor(lat / cell), math.floor(lon / cell)
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                for tlat, tlon in grid.get((cx + dx, cy + dy), []):
                    dist = haversine(lat, lon, tlat, tlon)
                    if best_m is None or dist < best_m:
                        best_m = dist
    if best_m is not None:
        return round(best_m, 2)
    # Fallback when all pairs exceed search_radius_m
    for row in source_rows:
        lat, lon = float(row["candidate_lat"]), float(row["candidate_lon"])
        for trow in target_rows:
            dist = haversine(lat, lon, float(trow["candidate_lat"]), float(trow["candidate_lon"]))
            if best_m is None or dist < best_m:
                best_m = dist
    return round(best_m, 2) if best_m is not None else None


def verify_split_leakage_guards(manifest_rows, guard_radius_m=2500, test_state_iso="IN-BR"):
    """Verify geographic separation, hash isolation, and final-test purity on split_manifest rows."""
    by_part = defaultdict(list)
    for row in manifest_rows:
        by_part[row["partition"]].append(row)

    train_rows = by_part["train"]
    val_rows = by_part["val"]
    test_rows = by_part["test"]
    all_original_test = [r for r in manifest_rows if r["split"] == "test"]

    train_hashes = {r["image_sha256"] for r in train_rows if r.get("image_sha256")}
    val_hashes = {r["image_sha256"] for r in val_rows if r.get("image_sha256")}
    shared_train_val_hashes = sorted(train_hashes & val_hashes)

    val_index = NeighbourIndex(val_rows)
    orig_test_index = NeighbourIndex(all_original_test)

    train_near_val = sum(1 for r in train_rows if val_index.near(r, guard_radius_m))
    dev_near_orig_test = sum(
        1 for r in (train_rows + val_rows) if orig_test_index.near(r, guard_radius_m)
    )

    test_violations = [
        r["image_name"]
        for r in test_rows
        if r["split"] != "test" or r["state_iso"] != test_state_iso
    ]
    dev_in_test_state = [
        r["image_name"]
        for r in (train_rows + val_rows)
        if r["state_iso"] == test_state_iso
    ]
    test_has_decoded_content = any(
        bool(r.get("box_count") or r.get("image_sha256")) for r in test_rows
    )

    min_train_val_m = _min_distance_between_sets(train_rows, val_rows)
    min_train_test_m = _min_distance_between_sets(train_rows, all_original_test)
    min_val_test_m = _min_distance_between_sets(val_rows, all_original_test)

    passed = (
        not shared_train_val_hashes
        and train_near_val == 0
        and dev_near_orig_test == 0
        and not test_violations
        and not dev_in_test_state
        and not test_has_decoded_content
    )

    return {
        "passed": passed,
        "guard_radius_m": guard_radius_m,
        "partition_counts": {k: len(v) for k, v in sorted(by_part.items())},
        "shared_train_val_image_hashes": len(shared_train_val_hashes),
        "train_within_guard_of_val": train_near_val,
        "dev_within_guard_of_any_original_test": dev_near_orig_test,
        "test_row_integrity_violations": len(test_violations),
        "dev_rows_in_test_state": len(dev_in_test_state),
        "test_rows_contain_decoded_content": test_has_decoded_content,
        "min_candidate_centre_distance_m": {
            "train_to_val": min_train_val_m,
            "train_to_original_test": min_train_test_m,
            "val_to_original_test": min_val_test_m,
        },
        "limitation": (
            "Candidate-centre spherical separation only; exact source GeoTIFF footprints remain unverified."
        ),
    }


def summarize_development_state_support(dataset_zip_path):
    """Compute per-partition and per-state class/negative-tile counts from development dataset.zip."""
    state_stats = defaultdict(
        lambda: {
            "tiles": 0,
            "positive_tiles": 0,
            "negative_tiles": 0,
            "boxes": Counter(),
        }
    )

    with zipfile.ZipFile(dataset_zip_path) as archive:
        with io.TextIOWrapper(archive.open("development_index.csv"), encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            part = row["partition"]
            if part not in ("train", "val"):
                raise ValueError(f"Unexpected partition in development archive: {part}")
            key = (part, row["state_iso"])
            entry = state_stats[key]
            entry["tiles"] += 1
            stem = Path(row["image_name"]).stem
            label_member = f"labels/{part}/{stem}.txt"
            lines = [
                line.strip()
                for line in archive.read(label_member).decode("utf-8").splitlines()
                if line.strip()
            ]
            if not lines:
                entry["negative_tiles"] += 1
            else:
                entry["positive_tiles"] += 1
                for line in lines:
                    cls_id = int(line.split()[0])
                    entry["boxes"][CLASSES[cls_id]] += 1

    formatted = []
    for (part, state_iso), stats in sorted(state_stats.items()):
        total_boxes = sum(stats["boxes"].values())
        formatted.append(
            {
                "partition": part,
                "state_iso": state_iso,
                "tiles": stats["tiles"],
                "positive_tiles": stats["positive_tiles"],
                "negative_tiles": stats["negative_tiles"],
                "negative_tile_share": round(stats["negative_tiles"] / stats["tiles"], 4),
                "total_boxes": total_boxes,
                "CFCBK_boxes": stats["boxes"].get("CFCBK", 0),
                "FCBK_boxes": stats["boxes"].get("FCBK", 0),
                "Zigzag_boxes": stats["boxes"].get("Zigzag", 0),
            }
        )
    return formatted


def build_phase5_report(
    manifest_path,
    dataset_zip_path,
    audit_path,
    baseline_val_path,
    baseline_regional_path,
    phase4_path,
):
    """Assemble the complete Phase 5 geographic generalisation and leakage report."""
    with Path(manifest_path).open(newline="", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    leakage = verify_split_leakage_guards(manifest_rows)
    state_support = summarize_development_state_support(dataset_zip_path)
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    baseline_val = json.loads(Path(baseline_val_path).read_text(encoding="utf-8"))
    baseline_reg = json.loads(Path(baseline_regional_path).read_text(encoding="utf-8"))
    phase4 = json.loads(Path(phase4_path).read_text(encoding="utf-8"))

    return {
        "phase": "Phase 5 — Geographic generalisation and leakage evaluation",
        "selected_model": "baseline_256_seed42",
        "original_split_leakage_from_audit": audit["cross_split_neighbour_pairs_within_1900m"],
        "split_v2_leakage_verification": leakage,
        "development_state_class_support": state_support,
        "baseline_generalisation": {
            "pooled_val": baseline_val,
            "regional_val": baseline_reg,
        },
        "phase4_augmentation_comparison": {
            "run_name": phase4["run_name"],
            "delta_mAP50_95": phase4["comparison_vs_baseline"]["delta_mAP50_95"],
            "outcome": "Negative result; baseline_256_seed42 retained.",
        },
        "test_isolation": {
            "final_test_state": "IN-BR",
            "final_test_tiles": leakage["partition_counts"]["test"],
            "test_evaluated_in_phase5": False,
        },
    }
