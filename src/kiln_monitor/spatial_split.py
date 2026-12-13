"""Research state splits using candidate centres, with explicit conservative guards.

No exact footprint or compliance-distance claim is made. No test labels are read.
"""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from .audit import CLASSES, haversine, parse_obb


class Ring:
    """Index polygon edges by latitude for ray casting and boundary exclusions."""
    def __init__(self, coordinates):
        self.rows = defaultdict(list)
        self.cell = .05
        points = [tuple(p[:2]) for p in coordinates]
        if len(points) < 4 or points[0] != points[-1]:
            raise ValueError("Boundary ring must be closed and have at least four vertices")
        self.bounds = (min(p[0] for p in points), min(p[1] for p in points),
                       max(p[0] for p in points), max(p[1] for p in points))
        for a, b in zip(points, points[1:]):
            for row in range(math.floor(min(a[1], b[1])/self.cell), math.floor(max(a[1], b[1])/self.cell)+1):
                self.rows[row].append((a, b))

    def contains(self, x, y):
        left, bottom, right, top = self.bounds
        if not (left <= x <= right and bottom <= y <= top):
            return False
        inside = False
        for (ax, ay), (bx, by) in self.rows[math.floor(y/self.cell)]:
            if (ay > y) != (by > y) and x < ax+(y-ay)*(bx-ax)/(by-ay):
                inside = not inside
        return inside

    def boundary_near_box(self, x, y, guard):
        # Bounding-box intersection deliberately over-excludes diagonal edges.
        # It never asserts a measured metre distance to an administrative boundary.
        for row in range(math.floor((y-guard)/self.cell), math.floor((y+guard)/self.cell)+1):
            for (ax, ay), (bx, by) in self.rows[row]:
                if (max(ax, bx) >= x-guard and min(ax, bx) <= x+guard and
                    max(ay, by) >= y-guard and min(ay, by) <= y+guard):
                    return True
        return False


class StateBoundaries:
    def __init__(self, geojson):
        if geojson.get("type") != "FeatureCollection":
            raise ValueError("Boundary input must be a GeoJSON FeatureCollection")
        crs = geojson.get("crs")
        if crs is not None and not any(v in str(crs).upper() for v in ("4326", "CRS84")):
            raise ValueError("Boundary CRS must be WGS84 longitude/latitude")
        self.states = []
        for feature in geojson["features"]:
            properties, geom = feature["properties"], feature["geometry"]
            name, iso = properties["shapeName"], properties["shapeISO"]
            if not iso or not iso.startswith("IN-"):
                raise ValueError(f"Missing/invalid state ISO for {name}")
            if geom["type"] not in ("Polygon", "MultiPolygon"):
                raise ValueError("Only polygon boundaries are supported")
            polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            rings = [[Ring(r) for r in polygon] for polygon in polygons]
            self.states.append((iso, name, rings))

    def locate(self, lon, lat, guard):
        if not (-180 <= lon <= 180 and -90 <= lat <= 90) or guard <= 0:
            raise ValueError("Invalid coordinate or boundary guard")
        matches = []
        for iso, name, polygons in self.states:
            for rings in polygons:
                if rings[0].contains(lon, lat) and not any(r.contains(lon, lat) for r in rings[1:]):
                    matches.append((iso, name, any(r.boundary_near_box(lon, lat, guard) for r in rings)))
                    break
        if len(matches) != 1:
            return None, None, "ambiguous_boundary" if matches else "outside_mapped_states"
        iso, name, near = matches[0]
        return iso, name, "boundary_guard" if near else None


class NeighbourIndex:
    def __init__(self, rows):
        self.grid = defaultdict(list)
        self.cell = .05
        for row in rows:
            lat, lon = float(row["candidate_lat"]), float(row["candidate_lon"])
            if not (-60 <= lat <= 60):
                raise ValueError("Neighbour index requires latitude within +/-60 degrees")
            self.grid[self.key(lat, lon)].append((lat, lon))

    def key(self, lat, lon):
        return math.floor(lat/self.cell), math.floor(lon/self.cell)

    def near(self, row, radius):
        lat, lon = float(row["candidate_lat"]), float(row["candidate_lon"])
        # At +/-60 degrees a degree of longitude is over 55 km; use 50 km as
        # a conservative bound to choose search cells, then evaluate haversine.
        reach = math.ceil(radius/(50000*self.cell))+1
        a, b = self.key(lat, lon)
        for dx in range(-reach, reach+1):
            for dy in range(-reach, reach+1):
                for other_lat, other_lon in self.grid.get((a+dx, b+dy), []):
                    if haversine(lat, lon, other_lat, other_lon) <= radius:
                        return True
        return False


def partition(rows, config):
    """Protect original test rows; never promote audited dev rows to final test."""
    val_isos = config.get("validation_state_isos") or [config["validation_state_iso"]]
    test_iso = config["final_test_state_iso"]
    if test_iso in val_isos:
        raise ValueError("Validation and final-test states must differ")
    radius = config["candidate_centre_exclusion_m"]
    if radius < 2000:
        raise ValueError("Candidate-centre exclusion below 2000m requires explicit method review")
    protected = [r for r in rows if r["split"] == "test" and r.get("candidate_lat")]
    protected_index = NeighbourIndex(protected)
    results = []
    for original in rows:
        row = dict(original)
        row["partition"], row["reason"] = "quarantine", ""
        if row["split"] == "test":
            if row["state_iso"] == test_iso and not row["location_issue"]:
                row["partition"] = "test"
                row["reason"] = "original_test_in_held_out_state"
            else:
                row["partition"] = "reserved_test"
                row["reason"] = "original_test_never_promoted_to_development"
        elif row["location_issue"]:
            row["reason"] = row["location_issue"]
        elif row["state_iso"] == test_iso:
            row["reason"] = "held_out_state_development_rows_excluded"
        elif row.get("image_sha256") in config.get("excluded_image_sha256", []):
            row["reason"] = "audited_constant_image_group"
        elif protected_index.near(row, radius):
            row["reason"] = "near_original_test_candidate_centre"
        else:
            row["partition"] = "val" if row["state_iso"] in val_isos else "train"
            row["reason"] = "state_assignment"
        results.append(row)
    validation_index = NeighbourIndex([r for r in results if r["partition"] == "val"])
    for row in results:
        if row["partition"] == "train" and validation_index.near(row, radius):
            row["partition"], row["reason"] = "quarantine", "near_validation_candidate_centre"
    return results


def build_splits(root, boundaries_path, config_path=None):
    config = json.loads((config_path or root/"configs/spatial_split.json").read_text(encoding="utf-8"))
    output = (root/config.get("output_directory", "artifacts/spatial")).resolve()
    output.relative_to(root.resolve())
    destination = output/"split_manifest.csv"
    if destination.exists():
        raise ValueError("A split manifest already exists. Preserve it; use a separate checkout for a new split design.")
    boundaries = StateBoundaries(json.loads(boundaries_path.read_text(encoding="utf-8")))
    iso_set = {s[0] for s in boundaries.states}
    val_isos = config.get("validation_state_isos") or [config["validation_state_iso"]]
    if not set(val_isos+[config["final_test_state_iso"]]) <= iso_set:
        raise ValueError("Chosen states not found in boundary input")
    with (root/"artifacts/audit/tile_inventory.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    coverage = Counter()
    for index, row in enumerate(rows):
        if row["candidate_lat"] and row["candidate_lon"]:
            iso, name, issue = boundaries.locate(float(row["candidate_lon"]), float(row["candidate_lat"]), config["boundary_guard_degrees"])
        else:
            iso, name, issue = None, None, "missing_candidate_coordinate"
        row.update(state_iso=iso or "", state_name=name or "", location_issue=issue or "")
        coverage[(row["split"], iso or "unassigned")] += 1
        if index % 10000 == 0:
            print(f"State lookup: {index:,}/{len(rows):,}", flush=True)
    results = partition(rows, config)
    counts = Counter(r["partition"] for r in results)
    for split in ("train", "val", "test"):
        if counts[split] < config["minimum_partition_tiles"]:
            raise ValueError(f"Insufficient {split} tiles ({counts[split]}). Review coverage before changing states.")
    # Independently re-check the candidate-centre isolation of the final partitions.
    train = [r for r in results if r["partition"] == "train"]
    val = [r for r in results if r["partition"] == "val"]
    test = [r for r in results if r["partition"] == "test"]
    heldout_index = NeighbourIndex(val+test)
    if any(heldout_index.near(r, config["candidate_centre_exclusion_m"]) for r in train):
        raise ValueError("Train/held-out candidate-centre isolation check failed")
    test_index = NeighbourIndex(test)
    if any(test_index.near(r, config["candidate_centre_exclusion_m"]) for r in val):
        raise ValueError("Validation/test candidate-centre isolation check failed")
    output.mkdir(parents=True, exist_ok=True)
    # Read development labels only, for class support; never open test labels.
    import pyarrow.parquet as pq
    dataset_manifest = json.loads((root/"artifacts/dataset_manifest.json").read_text())
    assignments = {r["image_name"]: r["partition"] for r in results}
    support = {split: Counter() for split in ("train", "val")}
    negatives = Counter()
    for source_split in ("train", "val"):
        item = next(f for f in dataset_manifest["files"] if f"/{source_split}/" in f["path"])
        with pq.ParquetFile(root/item["path"]) as parquet:
            for batch in parquet.iter_batches(batch_size=512, columns=["image_name", "yolo_obb_label"]):
                for row in batch.to_pylist():
                    selected = assignments.get(row["image_name"])
                    if selected in support:
                        negatives[selected] += int(not row["yolo_obb_label"])
                        for line in row["yolo_obb_label"]:
                            support[selected][CLASSES[parse_obb(line)[0]]] += 1
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    def sha(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"status": "candidate_state_split_generated; exact source footprints still unverified",
              "config": config, "partition_counts": dict(counts),
              "quarantine_reasons": dict(Counter(r["reason"] for r in results if r["partition"] == "quarantine")),
              "state_tile_counts": [{"source_split": a, "state_iso": b, "tiles": c} for (a,b),c in sorted(coverage.items())],
              "input_inventory_sha256": sha(root/"artifacts/audit/tile_inventory.csv"),
              "boundary_sha256": sha(boundaries_path), "split_manifest_sha256": sha(destination),
              "boundary_input_path": str(boundaries_path),
              "boundary_provenance_note": "Expected source SHA256 specified in config; downloader verifies it. Actual input hash is recorded separately.",
              "dataset_revision": dataset_manifest["revision"],
              "development_class_support": {k: dict(v) for k,v in support.items()},
              "development_negative_tiles": dict(negatives),
              "test_content_decoded": False,
              "minimum_centre_separation_verified_m": config["candidate_centre_exclusion_m"],
              "training_ready": False,
              "remaining_gate": "Review class support on development partitions and source-location uncertainty before export/training."}
    (output/"split_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["partition_counts"], indent=2))
    return report
