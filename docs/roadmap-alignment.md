# Roadmap alignment

The supplied eight-phase roadmap and our approved nine-phase plan share the core
workflow. Retain the original 12 weeks / 240–300 hours and explicit phase reviews.
The eight-week estimate is not adopted. Current state: setup checks passed;
data exploration has not started.

| Supplied roadmap | Our implementation plan |
| --- | --- |
| 1: Problem and rules | Scope during setup; official-rule verification before compliance implementation |
| 2: Dataset preparation | Phase 2 data audit and exploration notebook |
| 3: Georeferencing | Evidence gathering in Phase 2; tested conversions and export in Phase 6 |
| 4: Detector and experiments | Phases 3–5; split design is moved ahead of training |
| 5: Receptor extraction | Phase 7 inputs, preserving source/date and mapping limitations |
| 6: PostGIS screening | Phase 7, metric CRS, verified configurable rules |
| 7: Web application | Phase 8, FastAPI and an interactive map |
| 8: Temporal monitoring | Optional extension after the core system passes delivery review |
| Testing and delivery | Dedicated Phase 9 |

## Corrections and boundaries

- Define spatial/state groups before any training, not in a later evaluation week.
  Random-split comparison is an explicitly leakage-prone diagnostic; it must not
  expose protected final-test areas. Model decisions use validation regions only.
- Inspect and visualise training examples first. Test predictions and test failure
  examples wait until the model, preprocessing and thresholds are frozen at delivery.
- The centre-based georeferencing equation in the supplied roadmap is conditional.
  Do not implement it without proving the filename's meaning, pixel conventions,
  source CRS, resolution and orientation. Prefer original affine transforms.
- No geographic polygons are claimed until alignment is validated. A notebook may
  display raw image-space labels before georeferencing is resolved.
- No copied numeric siting thresholds become active without dated official clauses,
  current applicability checks and an explicit measurement basis.
- PostgreSQL geography can calculate geodesic distances; the approved implementation
  will use a suitable metric CRS and may cross-check geodesic distances. Neither
  method justifies using unverified geometry or a web-map projection for measurement.
- React is an option, not a confirmed user skill. FastAPI and Leaflet remain the
  provisional minimal app; choose the frontend during its phase review.
- Temporal monitoring requires aligned repeated observations and separate validation.
  A missed detection does not establish that a kiln disappeared or relocated.

## Delhi scope concern

The user selected Delhi, provisionally recorded as Delhi NCT. Do not silently
expand it to the NCR. On 2026-12-13, the official DPCC published prohibited-industry
list was found to include brick kilns using fresh earth as raw material and coal
as fuel. This is a jurisdiction/scope warning, not an implemented legal conclusion:
the list page does not supply a current consolidated applicability assessment,
and satellite appearance cannot establish those material/fuel conditions.

Review whether the demonstration should also include an adjacent NCR district
(such as Sonipat, Haryana), subject to user agreement and actual dataset coverage.
Each jurisdiction requires separate rules. No boundary/config expansion has been made.

Source: [DPCC prohibited industries](https://www.dpcc.delhigovt.nic.in/uploads/sitedata/MPD.html).

## Licence discrepancy confirmed

On 2026-12-13, the Hugging Face card stated CC BY-NC 4.0 while the benchmark GitHub
README stated CC BY-NC-SA 4.0. Preserve both notices and treat redistribution terms
as unresolved pending clarification. No maintainer has been contacted.

Sources: [Hugging Face card](https://huggingface.co/datasets/SustainabilityLabIITGN/SentinelKilnDB),
[benchmark README](https://github.com/rishabh-mondal/SENTINELKILNDB_NeurIPS_2025).

## Existing research

Detection plus proximity/density policy screening and temporal inventory analysis
already appear in the 2024 paper *Scalable Methods for Brick Kiln Detection and
Compliance Monitoring from Satellite Imagery: A Deployment Case Study in India*.
The original detection benchmark also evaluates geographic generalisation.
Present our system as reproduction/engineering and measured extension, without
claiming those ideas themselves are novel.

Source: [2024 paper](https://arxiv.org/abs/2402.13796).

## Next phase deliverable, pending approval

Inspect the actual training Parquet schema and representative records before
writing a loader. Then create `notebooks/01_dataset_exploration.ipynb` backed by
reusable audit code: image modes and bytes, actual class/coordinate encodings,
label validity, class balance, box sizes, negative tiles and train-only overlays.
Record georeferencing evidence and limitations; establish protected spatial groups
before any model work. Do not load all image bytes into memory together.
