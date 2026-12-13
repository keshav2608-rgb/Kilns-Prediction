# Phase 2 — data audit and review

Dataset revision: `48242579f58fbec5b40316f9eb03aac573676f2e`.
Run date: 2026-12-13. Seed: 42. No detector has been trained.

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts/audit_data.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Open [the exploration notebook](../notebooks/01_dataset_exploration.ipynb).
The full machine-readable results are in `artifacts/audit/audit.json`.
Raw data are immutable. The audit does not clip coordinates, drop records,
convert quadrilaterals or create training splits.

## Verified schema and images

| Column | Actual Arrow type | Meaning |
| --- | --- | --- |
| image_name | string | latitude_longitude.png candidate location |
| image | binary | Encoded PNG bytes |
| dota_label | list of strings | Pixel-space vertices, class name, difficulty |
| yolo_aa_label | list of strings | Numeric class, normalised centre/width/height |
| yolo_obb_label | list of strings | Numeric class, eight normalised vertex coordinates |

All 71,856 training and 23,952 validation images decode as 128 × 128 RGB PNGs.
They are display RGB patches, not the original multispectral reflectance arrays.
The first inspected PNG headers specify 8-bit RGB; no reflectance calibration,
CRS, affine or acquisition-date fields exist in the inspected schema.
The underscore naming convention differs from the card's comma example.

The test file has 18,492 rows. Only its schema, row count and `image_name` column
were accessed. No test image or label was decoded or used for statistics.
An integration test enforces filename-only column projection using deliberately
invalid synthetic test image/label content.

## Class balance (box appearances, not unique physical kilns)

| Class ID | Name | Train boxes | Validation boxes |
| --- | --- | ---: | ---: |
| 0 | CFCBK | 2,032 | 649 |
| 1 | FCBK | 34,292 | 11,339 |
| 2 | Zigzag | 27,463 | 9,054 |
| Total | | 63,787 | 21,042 |

Training CFCBK share is approximately 3.19%. Preserve the class and report its AP
and sample counts separately. Sampling or augmentation experiments come later;
do not balance away the real-world evaluation distribution.

Rows with no stored OBBs: 24,642 train and 8,214 validation. These are stored
negative examples; absence of labels is not proof of exhaustive human annotation.
The published test negative count has not been audited.

## Label checks and object sizes

No malformed/out-of-range/nonfinite OBBs, unknown class IDs, crossed/degenerate
quadrilaterals, duplicate annotation lines, or alternative-format mismatches were
found in the scanned train/validation records. DOTA vertex comparisons allowed
0.011 pixel for its two-decimal rounding; AABB comparisons allowed 0.000003
normalised units. These are audit tolerances, not legal or positional tolerances.

| Statistic | Train | Validation |
| --- | ---: | ---: |
| Median polygon area, pixel² | 48.44 | 48.45 |
| Median short side, pixels | 4.85 | 4.85 |
| Median long side, pixels | 9.94 | 9.96 |
| Short side under 3 pixels, boxes | 189 | 74 |
| Constant-colour images | 16 | 2 |

Side lengths are opposite-edge means for four-sided annotations. Kiln type
classification at these dimensions is difficult; confidence is not proof of type.
Enlarging an image will not create additional observed detail.

### Quadrilateral versus rotated rectangle

30,299 train and 9,902 validation boxes trigger a diagnostic corner-cosine >0.05.
They are still valid convex quadrilaterals. Do not call them corrupt labels.
Some oriented detectors fit a rotated rectangle, changing the geometry.

We computed each convex quadrilateral's IoU with its minimum-area enclosing
rectangle by testing edge-aligned enclosing rectangles. Median IoU is 0.97835
train / 0.97878 validation; minimum is 0.88708 / 0.88753. There are 21 / 11 boxes
below 0.90. A YOLO conversion policy must be explicit, tested and recorded before
training; keep original quadrilaterals for evaluation and provenance.

The warnings file stores only the first 500 issue events, not every issue and
not 500 distinct images. Aggregate counts are complete.

## Duplicates and candidate geographic leakage

No duplicate filenames were found across or within the three published splits.
One byte-identical image group spans 16 training and 2 validation rows. Those
counts match the constant-image totals; these tiles should be investigated as
uninformative inputs rather than interpreted as evidence of a repeated kiln.
The audit has not compared test image bytes.

Using rounded filename candidate centres and an exploratory 1,900 m radius:

| Published split pair | Candidate neighbour pairs |
| --- | ---: |
| Train / validation | 70,534 |
| Train / test | 55,168 |
| Validation / test | 18,344 |

These are pairs of nearby tile centres, not verified overlapping footprints,
duplicate kilns or independent samples. The radius is a diagnostic heuristic
motivated by the advertised 1.28 km square patch, not an activated siting rule.
Approximate centre extent is latitude 20.1249–37.4794, longitude 60.8606–95.9220.
We have not assigned these coordinates to states or asserted Delhi coverage.

Before training, obtain documented administrative boundaries, verify location
semantics, group potentially overlapping sources and apply conservative boundary
buffers. Do not use the published split as proof of independent geographic testing.
If the protected published test is retained, quarantine neighbouring train/val
tiles before tuning; if a new state test is created, first freeze and protect it.
No final split manifest is claimed yet.

## Georeferencing blocker

See [the evidence and required inputs](georeferencing-evidence.md).
Current release files do not establish a per-tile affine transform. Reconstructing
a precise 10 m UTM grid from a rounded filename would add unverified assumptions.
No QGIS alignment or georeferenced kiln polygon is claimed.

Two practical paths need review: recover release-linked metadata, or preserve
transforms on newly acquired GeoTIFFs for mapped inference while using the release
for image-space modelling. The latter still needs credible geographic isolation.

## Review gate and learning exercise

The data audit and notebook are ready; Phase 3 has not started. Exact georeferencing,
state assignments, final spatial split manifests and QGIS validation remain open.
No new rules, distances or model results have been invented.

Your exercise in the notebook: calculate the training negative-row percentage,
explain annotation counts versus physical-kiln counts, and inspect one tile per
class. Review the geometry-conversion and spatial-isolation decisions before
authorising model work.
