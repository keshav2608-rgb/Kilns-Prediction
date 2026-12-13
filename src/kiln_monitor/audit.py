"""Audit the inspected SentinelKilnDB schema; never train or silently repair labels."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re

from PIL import Image, ImageDraw
import pyarrow.parquet as pq

CLASSES = {0: "CFCBK", 1: "FCBK", 2: "Zigzag"}
COLOURS = {0: "#ff6464", 1: "#ffd166", 2: "#55efb0"}
SCHEMA = {"image_name": "string", "image": "binary", "dota_label": "list<element: string>",
          "yolo_aa_label": "list<element: string>", "yolo_obb_label": "list<element: string>"}


def parse_name(name):
    match = re.fullmatch(r"(-?\d+\.\d+)_(-?\d+\.\d+)\.png", name)
    if not match:
        raise ValueError("unexpected filename")
    lat, lon = map(float, match.groups())
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("coordinate outside geographic range")
    return lat, lon


def parse_obb(line):
    tokens = line.split()
    if len(tokens) != 9:
        raise ValueError("OBB requires class and eight coordinates")
    try:
        class_id = int(tokens[0])
        coords = list(map(float, tokens[1:]))
    except ValueError as exc:
        raise ValueError("invalid numeric OBB") from exc
    if class_id not in CLASSES:
        raise ValueError("unknown class")
    if not all(math.isfinite(c) and 0 <= c <= 1 for c in coords):
        raise ValueError("coordinate nonfinite or outside [0,1]")
    points = list(zip(coords[::2], coords[1::2]))
    turns = []
    for i in range(4):
        a, b, c = points[i], points[(i+1) % 4], points[(i+2) % 4]
        turns.append((b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]))
    if not (all(t > 1e-12 for t in turns) or all(t < -1e-12 for t in turns)):
        raise ValueError("degenerate, crossed or nonconvex quadrilateral")
    return class_id, points


def box_stats(points, width=128, height=128):
    pixel = [(x*width, y*height) for x, y in points]
    area = abs(sum(pixel[i][0]*pixel[(i+1) % 4][1] - pixel[(i+1) % 4][0]*pixel[i][1]
                   for i in range(4))) / 2
    edges = [math.dist(pixel[i], pixel[(i+1) % 4]) for i in range(4)]
    # Opposite-edge means accommodate rounded, slightly nonrectangular quads.
    sides = [(edges[0]+edges[2])/2, (edges[1]+edges[3])/2]
    orthogonality = []
    for i in range(4):
        a, b, c = pixel[i], pixel[(i+1) % 4], pixel[(i+2) % 4]
        orthogonality.append(abs(((b[0]-a[0])*(c[0]-b[0]) + (b[1]-a[1])*(c[1]-b[1])) /
                                 (edges[i]*edges[(i+1) % 4])))
    enclosing_areas = []
    for i in range(4):
        a, b = pixel[i], pixel[(i+1) % 4]
        ux, uy = (b[0]-a[0])/edges[i], (b[1]-a[1])/edges[i]
        along = [x*ux+y*uy for x, y in pixel]
        across = [-x*uy+y*ux for x, y in pixel]
        enclosing_areas.append((max(along)-min(along))*(max(across)-min(across)))
    return {"area_px2": area, "short_side_px": min(sides), "long_side_px": max(sides),
            "max_abs_corner_cosine": max(orthogonality),
            "enclosing_rectangle_iou": min(1, area/min(enclosing_areas))}


def summary(values):
    ordered = sorted(values)
    if not ordered:
        return None
    def percentile(q):
        pos = (len(ordered)-1)*q
        lo, hi = math.floor(pos), math.ceil(pos)
        return ordered[lo] + (ordered[hi]-ordered[lo])*(pos-lo)
    return {"min": ordered[0], "p10": percentile(.1), "median": percentile(.5),
            "p90": percentile(.9), "max": ordered[-1]}


def crosscheck(row, boxes):
    """Check stored AABB and DOTA against the same OBB, preserving row ordering."""
    errors = []
    if len(row["dota_label"]) != len(boxes) or len(row["yolo_aa_label"]) != len(boxes):
        return ["annotation_count_mismatch"]
    for (class_id, points), dota, aa in zip(boxes, row["dota_label"], row["yolo_aa_label"]):
        d, a = dota.split(), aa.split()
        try:
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            expected_aa = [(min(xs)+max(xs))/2, (min(ys)+max(ys))/2,
                           max(xs)-min(xs), max(ys)-min(ys)]
            if (len(a) != 5 or int(a[0]) != class_id or
                any(not math.isfinite(float(v)) or abs(float(v)-e) > 3e-6
                    for v, e in zip(a[1:], expected_aa))):
                errors.append("aabb_mismatch")
            expected_dota = [v*128 for p in points for v in p]
            if (len(d) != 10 or d[8] != CLASSES[class_id] or d[9] not in ("0", "1") or
                any(not math.isfinite(float(v)) or abs(float(v)-e) > .011
                    for v, e in zip(d[:8], expected_dota))):
                errors.append("dota_mismatch")
        except (ValueError, IndexError):
            errors.append("malformed_alternative_annotation")
    return errors


def contact_sheet(samples, path):
    sheet = Image.new("RGB", (5*280, math.ceil(len(samples)/5)*305), "#19212b")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(samples):
        im = Image.open(io.BytesIO(row["image"])).convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
        overlay = ImageDraw.Draw(im)
        for line in row["yolo_obb_label"]:
            try:
                cls, points = parse_obb(line)
            except ValueError:
                continue
            polygon = [(x*256, y*256) for x, y in points]
            overlay.line(polygon+[polygon[0]], fill=COLOURS[cls], width=2)
            overlay.text(polygon[0], CLASSES[cls], fill=COLOURS[cls])
        x, y = (i % 5)*280+10, (i//5)*305+8
        sheet.paste(im, (x, y))
        draw.text((x, y+260), row["image_name"], fill="white")
        draw.text((x, y+275), f"{len(row['yolo_obb_label'])} annotations", fill="white")
    sheet.save(path)


def audit(root, output):
    manifest = json.loads((root/"artifacts/dataset_manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    report = {"dataset_revision": manifest["revision"], "seed": 42, "batch_size": 128,
              "test_policy": "filename column only; no test images or labels decoded",
              "georeferencing_status": "unverified; filenames are approximate candidate centres",
              "splits": {}}
    names = defaultdict(list)
    hashes = defaultdict(list)
    positions = []
    examples = defaultdict(list)
    example_seen = Counter()
    rng = random.Random(42)
    issues = []
    with (output/"tile_inventory.csv").open("w", newline="", encoding="utf-8") as inv:
        writer = csv.writer(inv)
        writer.writerow(["split", "image_name", "candidate_lat", "candidate_lon", "box_count", "image_sha256"])
        for split in ("train", "val", "test"):
            item = next(f for f in manifest["files"] if f"/{split}/" in f["path"])
            parquet = pq.ParquetFile(root/item["path"])
            actual_schema = {f.name: str(f.type) for f in parquet.schema_arrow}
            if actual_schema != SCHEMA:
                raise ValueError(f"Unexpected {split} schema: {actual_schema}")
            stats = {"rows": parquet.metadata.num_rows, "row_groups": parquet.num_row_groups,
                     "schema": actual_schema}
            report["splits"][split] = stats
            counts, image_specs, errors = Counter(), Counter(), Counter()
            areas, short_sides, long_sides, rectangle_ious = [], [], [], []
            class_sizes = defaultdict(list)
            constant_images = 0
            negatives = duplicates = 0
            columns = ["image_name"] if split == "test" else list(SCHEMA)
            print(f"Auditing {split}: {stats['rows']} rows ({'names only' if split == 'test' else 'images and labels'})", flush=True)
            for batch in parquet.iter_batches(batch_size=128, columns=columns):
                for row in batch.to_pylist():
                    name = row["image_name"]
                    names[name].append(split)
                    try:
                        lat, lon = parse_name(name)
                        positions.append((split, name, lat, lon))
                    except (ValueError, TypeError):
                        lat = lon = None
                        errors["filename_invalid"] += 1
                    if split == "test":
                        writer.writerow([split, name, lat, lon, "", ""])
                        continue
                    row_errors = []
                    boxes = []
                    labels = row["yolo_obb_label"]
                    if labels is None:
                        row_errors.append("null_labels")
                        labels = []
                    negatives += int(not labels)
                    duplicates += len(labels)-len(set(labels))
                    for line in labels:
                        try:
                            cls, points = parse_obb(line)
                            boxes.append((cls, points))
                            counts[CLASSES[cls]] += 1
                            dims = box_stats(points)
                            areas.append(dims["area_px2"])
                            short_sides.append(dims["short_side_px"])
                            long_sides.append(dims["long_side_px"])
                            rectangle_ious.append(dims["enclosing_rectangle_iou"])
                            class_sizes[CLASSES[cls]].append(dims["short_side_px"])
                            if dims["max_abs_corner_cosine"] > .05:
                                row_errors.append("nonrectangular_quad_warning")
                        except (ValueError, TypeError) as exc:
                            row_errors.append(str(exc))
                    if len(boxes) == len(labels):
                        try:
                            row_errors.extend(crosscheck(row, boxes))
                        except TypeError:
                            row_errors.append("null_alternative_labels")
                    payload = row["image"]
                    digest = hashlib.sha256(payload).hexdigest()
                    hashes[digest].append((split, name))
                    try:
                        with Image.open(io.BytesIO(payload)) as image:
                            image.load()
                            image_specs[f"{image.format}/{image.mode}/{image.width}x{image.height}"] += 1
                            constant_images += int(all(lo == hi for lo, hi in image.getextrema()))
                            if image.format != "PNG" or image.mode != "RGB" or image.size != (128, 128):
                                row_errors.append("unexpected_image_spec")
                            if image.info:
                                row_errors.append("image_has_metadata_review")
                    except (OSError, ValueError) as exc:
                        row_errors.append(f"image_decode_failed: {type(exc).__name__}")
                    errors.update(row_errors)
                    for err in row_errors:
                        if len(issues) < 500:
                            issues.append({"split": split, "image_name": name, "issue": err})
                    writer.writerow([split, name, lat, lon, len(labels), digest])
                    if split == "train":
                        keys = ["random"] + [CLASSES[c] for c in set(c for c, _ in boxes)]
                        for key in keys:
                            example_seen[key] += 1
                            limit = 20 if key == "random" else 10
                            group = examples[key]
                            if len(group) < limit:
                                group.append(row)
                            else:
                                index = rng.randrange(example_seen[key])
                                if index < limit:
                                    group[index] = row
            stats["filename_errors"] = errors["filename_invalid"]
            if split != "test":
                stats.update({"valid_box_counts": dict(counts), "negative_rows": negatives,
                              "duplicate_label_lines": duplicates, "image_specs": dict(image_specs),
                              "issues": dict(errors), "box_area_px2": summary(areas),
                              "short_side_px": summary(short_sides), "long_side_px": summary(long_sides),
                              "short_side_under_3_px": sum(v < 3 for v in short_sides),
                              "short_side_px_by_class": {k: summary(v) for k, v in class_sizes.items()},
                              "constant_image_rows": constant_images,
                              "enclosing_rectangle_iou": summary(rectangle_ious),
                              "enclosing_rectangle_iou_under_0_9": sum(v < .9 for v in rectangle_ious)})
            parquet.close()
    same_names = {name: splits for name, splits in names.items() if len(splits) > 1}
    same_bytes = {sha: records for sha, records in hashes.items() if len(records) > 1}
    report["duplicate_filename_groups"] = len(same_names)
    report["duplicate_image_byte_groups_train_val"] = len(same_bytes)
    report["cross_split_filename_groups"] = sum(len(set(v)) > 1 for v in same_names.values())
    report["cross_split_image_byte_groups_train_val"] = sum(len(set(s for s, _ in v)) > 1 for v in same_bytes.values())
    # A conservative candidate-neighbour search, not proof of footprint overlap.
    # 0.025-degree cells only index candidates; haversine determines the distance.
    grid = defaultdict(list)
    pairs = Counter()
    pair_examples = []
    latitudes, longitudes = [], []
    with (output/"candidate_neighbours.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split_a", "name_a", "split_b", "name_b", "candidate_centre_distance_m"])
        for split, name, lat, lon in positions:
            latitudes.append(lat)
            longitudes.append(lon)
            if not (-60 <= lat <= 60):
                raise ValueError("Neighbour grid coverage requires review outside +/-60 latitude")
            cell = (math.floor(lat/.025), math.floor(lon/.025))
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    for other_split, other_name, other_lat, other_lon in grid[(cell[0]+dx, cell[1]+dy)]:
                        if split == other_split:
                            continue
                        distance = haversine(lat, lon, other_lat, other_lon)
                        if distance <= 1900:
                            key = "-".join(sorted([split, other_split]))
                            pairs[key] += 1
                            record = [other_split, other_name, split, name, round(distance, 2)]
                            writer.writerow(record)
                            if len(pair_examples) < 10:
                                pair_examples.append(record)
            grid[cell].append((split, name, lat, lon))
    report["candidate_coordinate_extent"] = {"lat": [min(latitudes), max(latitudes)],
                                              "lon": [min(longitudes), max(longitudes)]}
    report["cross_split_neighbour_pairs_within_1900m"] = dict(pairs)
    report["neighbour_method"] = "Rounded filename centres; spherical haversine, 1900m exploratory radius, not a legal threshold or verified footprint overlap."
    report["spatial_split_status"] = "BLOCKED: authoritative state boundaries and verified tile footprints required before final split manifests"
    for key, rows in examples.items():
        contact_sheet(rows, output/f"train_{key}_overlays.png")
    coverage_plot(positions, output/"candidate_centres.png")
    (output/"issues_first_500.json").write_text(json.dumps(issues, indent=2)+"\n")
    (output/"duplicates.json").write_text(json.dumps({"filenames": same_names, "image_bytes": same_bytes}, indent=2)+"\n")
    (output/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def haversine(lat1, lon1, lat2, lon2):
    a, b = math.radians(lat1), math.radians(lat2)
    h = math.sin((b-a)/2)**2 + math.cos(a)*math.cos(b)*math.sin(math.radians(lon2-lon1)/2)**2
    return 6371008.8*2*math.asin(math.sqrt(min(1, h)))


def coverage_plot(positions, path):
    # Approximate centres only, no inferred polygons or unverified administrative labels.
    im = Image.new("RGB", (1000, 650), "#19212b")
    draw = ImageDraw.Draw(im)
    lats, lons = [r[2] for r in positions], [r[3] for r in positions]
    low_x, high_x, low_y, high_y = min(lons), max(lons), min(lats), max(lats)
    for split, _, lat, lon in positions:
        x = 40+(lon-low_x)/max(high_x-low_x, .001)*920
        y = 590-(lat-low_y)/max(high_y-low_y, .001)*530
        draw.point((x, y), fill={"train": "#ffd166", "val": "#55efb0", "test": "#ff6464"}[split])
    draw.text((20, 15), "Approximate filename centres; no verified footprints or state boundaries", fill="white")
    draw.text((20, 35), "train: yellow | val: green | test names only: red", fill="white")
    draw.text((20, 615), f"Longitude {low_x:.4f} .. {high_x:.4f}; Latitude {low_y:.4f} .. {high_y:.4f}", fill="white")
    im.save(path)
