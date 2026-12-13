# Phase 3 — GPU baseline handoff

Latest status: baseline training, aggregate validation, regional validation and
initial plot review are complete. Read [the baseline review](baseline-results.md).
Do not rerun training or earlier diagnostic cells. Save the Step 8 archives
outside Colab before disconnecting. Phase 4 has a proposed augmentation recipe;
no experiment results exist yet. Earlier handoff instructions below are retained
as the reproducibility record.

Current action: the 256-pixel diagnostic has passed review. Reopen the notebook
and run **Step 6**, then Steps 7–8. Step 6 is enabled and starts a fresh full
baseline at 256 pixels; earlier 128-pixel references below describe the initial
plan. See the final section of [the diagnostic review](diagnostic-review.md) for
the measured assignment issue and controlled comparison. No full-baseline result
is claimed before that run completes.

Update: the first 100-epoch diagnostic has now run on a T4. Its same-subset recall
was approximately 0.506; the full baseline remained disabled. Read
[the diagnostic review](diagnostic-review.md) and run the added Step 5b before
enabling full training. The earlier handoff validation notes below describe the
state before this first user-run GPU execution.

## Data review and revised validation

Boundary download and original split generation succeeded. The boundary and split
hashes were independently verified. Haryana-only validation had no CFCBK boxes
and no negative tiles, so it could not support three-class model selection.

The original `artifacts/spatial/` files remain unchanged. Version 2 in
`artifacts/spatial_v2/` holds out Haryana plus Gujarat for validation, using only
development information to make that choice. Bihar's original test membership
is unchanged and its image/label content remains closed.

| Partition | Tiles | CFCBK boxes | FCBK boxes | Zigzag boxes | No-box tiles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 19,302 | 1,338 | 12,947 | 7,898 | 1,627 |
| Validation (Haryana + Gujarat) | 2,719 | 43 | 916 | 1,487 | 872 |
| Final test (Bihar) | 1,363 | Not inspected | Not inspected | Not inspected | Not inspected |

All retained development tiles were rechecked against all original test candidate
centres using the 2,500 m exclusion. State grouping and validation/train exclusion
also pass the generator checks. These are candidate-centre controls, not verified
source-footprint overlap guarantees. Rounded filenames and original scene/date
uncertainty remain limitations. No mapped-distance claims are authorised.

`review.json` approves an explicitly qualified **image-space baseline**. It does
not assert exact georeferencing. `split_report.json` remains the original generated
record, including its pre-review `training_ready: false`; the separate review is
the gate consumed by the exporter. No record was silently rewritten as a result.

## Files already prepared locally

- `artifacts/baseline/dataset.zip`: 19,302 train and 2,719 validation images,
  original YOLO OBB labels, split/source index, YAML configurations, a 16-image
  diagnostic subset and provenance. No test data are exported.
- `artifacts/baseline/dataset.json`: archive size and SHA256.
- `notebooks/02_baseline_gpu.ipynb`: cloud training workflow, direct environment
  pins, hardware/weights/environment recording, geometry conversion check,
  overfit diagnostic, optional full baseline and validation metrics.
- `requirements-gpu.in`: GPU direct pins, separate from the Windows lock.

The archive is about 681 MiB. Its SHA256 is
`e178abd10180a95b47dfaa87a4034ab6f78bf5deb61de74812d6a29018bcd37f`.
The GPU notebook verifies this exact hash before extraction.

## What to run next

### Colab inside VS Code

Open `notebooks/02_baseline_gpu.ipynb` in VS Code. Choose **Select Kernel > Colab >
New Colab Server**, select an available GPU machine and sign in. Right-click the
local `artifacts/baseline/dataset.zip` in Explorer and choose **Upload to Colab**.
Check the remote path in the Colab Contents panel; the notebook defaults to
`/content/dataset.zip` with `USE_COLAB_DRIVE=False`. Edit that path if necessary.
Your local Windows paths are not visible to the remote Colab kernel.

If the large VS Code upload fails, use `artifacts/baseline/upload_parts/`.
Six `dataset.zip.partNNN` files (at most 128 MiB each) and `upload_manifest.json`
have been generated locally. Upload them **one at a time** to `/content`.
The updated archive cell checks each part's size and SHA256, joins them in order,
then verifies the complete archive hash before extraction. No public file sharing
or Google Drive access is required for this route. Keep `USE_COLAB_DRIVE=False`.
The actual notebook join code was executed locally on these parts and reproduced
the original archive SHA256. Remote upload itself is still unverified.

Run cells through the overfit diagnostic. Google Drive is optional. If you prefer
Drive, enable `USE_COLAB_DRIVE` and use **Colab: Mount Google Drive to Server...**
from the command palette, or the notebook's existing mount cell.

Official [VS Code Colab guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide).

### Browser Colab or Kaggle alternative

1. Put `dataset.zip` in your private Google Drive folder `brick-kiln-monitor`.
2. Open `02_baseline_gpu.ipynb` in Colab, select a GPU runtime and set
   `USE_COLAB_DRIVE=True`. Kaggle also
   works: attach the archive privately, set `USE_COLAB_DRIVE=False` and edit
   `ARCHIVE` to its actual mounted path.
3. Run through the overfit diagnostic. Inspect `results.png` and prediction
   examples. It uses the same 16 training tiles for fit/diagnostic evaluation;
   those scores must not be described as held-out performance.
4. After that diagnostic is satisfactory, set `RUN_BASELINE=True` and run the
   full baseline cell. Return its actual `results.csv`, `args.yaml`, runtime
   metadata and prediction examples for review.
5. Save the output archives before the hosted runtime expires. Saving to Drive
   is a user-run action, not an automatic publication step.

The first setup cell may download large GPU dependencies. Use a fresh Linux GPU
runtime; do not install these pins into the laptop audit environment. CUDA/driver
compatibility and the complete resolved environment are unverified until this
notebook runs on the selected GPU. The notebook records the resolved freeze rather
than claiming the Windows lock reproduces Linux/CUDA.

## Baseline definition and geometry

YOLO11n-OBB, pretrained initialisation, 128-pixel input, seed 42, maximum 100 epochs,
patience 20, AdamW, batch 32, no augmentation, no RAM image cache. Reinitialise
from the original pretrained checkpoint after the diagnostic. Training code and
weights are not installed/run locally, and no model results are claimed yet.

The pinned Ultralytics implementation uses OpenCV minimum-area rectangle fitting
inside its quadrilateral conversion. Exported source labels remain unchanged.
The notebook cross-checks that conversion on a synthetic skewed quadrilateral
in the actual GPU environment before training.

Framework AP is fitted-rectangle AP and must be labelled accordingly. Original
quadrilateral polygon mAP needs a separate evaluator later. Class-absent AP is
reported as null, rather than copying an aggregate metric. Report the 43-example
validation support alongside CFCBK AP. Per-region validation and full pipeline
timing remain subsequent evaluation work; framework timing alone is insufficient.

Sources: [pinned conversion implementation](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/utils/ops.py),
[pinned trainer defaults](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/cfg/default.yaml),
[PyTorch version pairs](https://pytorch.org/get-started/previous-versions/).

## Licensing and validation status

This remains a noncommercial project. Preserve the SentinelKilnDB licence
discrepancy notices, attribution and citations. Ultralytics is AGPL-3.0 / commercial
dual licensed; its pretrained OBB weights have DOTA dataset provenance and associated
academic-use considerations. Do not assume this combination grants unrestricted
commercial deployment rights.

35 local tests pass, including export protection and annotation preservation.
Both real data export and archive integrity checks ran. GPU notebook cells were
syntax-checked only; GPU installation, geometry cross-check, training and metric
APIs have not been exercised in this session. Phase 3 remains incomplete until
the actual GPU run is reviewed. No Phase 4 experiments have started.
