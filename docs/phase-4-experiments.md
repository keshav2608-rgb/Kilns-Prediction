# Current status

The augmentation training completed; detailed evaluation/checkpoint preservation did not. Later sections document recovered logs. Remaining original comparisons are unrun. `scripts/run_experiment.py` provides development-only GPU runs for input 512, model size, capped imbalance sampling and YOLOv8n-OBB as an alternative YOLO architecture (not an independent framework). Because Bihar was already evaluated, new runs are exploratory.

# Phase 4 — controlled comparisons

The user has confirmed saving the Phase 3 archives. Their external/local storage
location is not visible in this workspace; this is user confirmation, not an
independent archive-integrity check. Baseline metrics and plots remain preserved
in the saved notebook and review artifacts.

## Experiment 1: augmentation recipe

Concrete configuration: `configs/experiments/augmentation_v1.json`.
Implementation: new Steps 9–12 at the end of `02_baseline_gpu.ipynb`.
No Phase 4 training or evaluation has run yet.

Hypothesis: mild flips and saturation/brightness variation may improve geographic
generalisation and background rejection. The baseline's decreasing training loss,
early validation peak and regional class confusion motivate the test. They do not
guarantee augmentation will help. This tests a bundled recipe, not the individual
causal contribution of each transform.

Fixed controls: YOLO11n-OBB, original pretrained checkpoint SHA256, immutable
development archive/splits, input 256, batch 32, seed 42, AdamW learning rate 0.001,
nominal batch 64, warmup 3 epochs, final learning-rate fraction 0.01, weight decay
0.0005, at most 100 epochs, patience 20, AMP disabled. Data and checkpoint hashes
are verified; actual baseline `args.yaml` is compared against fixed settings
before training. A mismatch stops the run rather than silently changing controls.

Changes: horizontal and vertical flip probabilities 0.5 each; saturation and
brightness variation 0.2 each. Rotation, geometric scale/translation, mosaic,
mixup and copy-paste remain disabled. Start from original pretrained weights,
not a diagnostic or trained baseline checkpoint. Preserve baseline artifacts.

## Required comparisons

- Aggregate development fitted-rectangle mAP50-95 is the primary metric.
- Record precision, recall, AP50, per-class AP/support, and per-state metrics.
- Compare both checkpoints on the same 872 validation tiles with no stored labels
  at confidence 0.25 and NMS IoU 0.7. Report predicted box counts by class and the
  fraction of such tiles receiving predictions. These are unmatched predictions
  relative to annotations, not independently verified physical false detections.
- Record training wall time, device/version metadata and framework timings.
  Framework timing is not complete system latency.
- Inspect curves and class confusion; preserve failures and degraded outcomes.

Do not average pooled and regional AP or substitute one for the other. Haryana
has no CFCBK ground truth, so that AP remains null. One seed gives a preliminary
comparison, not a robust causal/statistical claim. No Bihar test content is opened.

## Run instructions

In the existing Colab GPU session, reopen the updated notebook and run **only
Steps 9, 10, 11 and 12**. Do not rerun baseline Step 6 or earlier diagnostics.
If the session has expired, first restore the development data and saved baseline
checkpoint/metadata; do not silently train another baseline.

Step 12 creates `phase4_outputs.zip` and `phase4_metadata.zip` on the remote runtime.
Download/preserve them before disconnecting. It includes previous runs so the
baseline comparison stays available. No publishing or public upload is automatic.

## Remaining Phase 4 scope

After reviewing this run, choose the next single comparison: input 512 versus 256,
small versus nano model, an explicit imbalance treatment, and one alternative
detector with a separately checked environment/licence. Repeat the most useful
comparisons across seeds as free compute permits. Do not run a full Cartesian
hyperparameter grid or repeatedly search validation thresholds without recording
the selection process. Keep the final test reserved until delivery.

## Reverified Experiment 1 results and archive checks

Reverified on 2026-12-14 against `notebooks/02_baseline_gpu.ipynb` and the
user-provided Step 8 archives (`~/Downloads/baseline_outputs.zip` and
`~/Downloads/baseline_metadata.zip`). Extracted evidence is saved in `artifacts/phase4_review/augmentation_v1_from_notebook.json` and
`artifacts/phase4_review/archive_verification.json`.

### Archive verification (Phase 3 Step 8)

- `baseline_outputs.zip` (86,372,265 bytes, SHA256
  `9888eafbca5f5513ed249fc02ff803efa3de228f8289909e61f83b076edd49be`, 89 files)
  contains `runs/baseline_256_seed42/weights/best.pt` (5,795,715 bytes, SHA256
  `4a0fa3f7ba1ab86d2dfa47f44995a0d8afb61f33af0ff730d260fb94e918fe81`), matching
  the Step 9 control printout.
- `runs/baseline_256_seed42/args.yaml` passes `verify_baseline_arguments(...)`
  against `configs/experiments/augmentation_v1.json`; non-overridden trainer
  defaults (`augment=False`, `auto_augment='randaugment'`, `erasing=0.4`,
  `bgr=0.0`, `cutmix=0.0`, `copy_paste_mode='flip'`) match identically between
  baseline and Experiment 1.
- `baseline_metadata.zip` (9,375 bytes, SHA256
  `7e0356c5cc423abfaaaa54551c897e4c3ca79d3fc98b68b279602efaefe704ca`) matches
  `artifacts/baseline_review/validation_metrics_from_notebook.json` and
  `artifacts/baseline_review/regional_validation_metrics_from_notebook.json`.
- Neither archive contains `augmentation_v1_seed42` because Step 12 did not run.

### Execution status in `notebooks/02_baseline_gpu.ipynb`

- **Step 9 (`phase4-controls`)**: ran and passed (`Controls verified`).
- **Step 10 (`phase4-training`)**: ran to completion (`augmentation_v1_seed42`,
  46 epochs, early stopping with `patience=20`, best checkpoint at epoch 26,
  1.762 hours / 6,375.73 s on Tesla T4).
- **Steps 11 (`phase4-evaluation`) and 12 (`phase4-preservation`)**: did not
  run (`outputs: []`) before Colab GPU quota was exhausted. Per-state (`IN-GJ` /
  `IN-HR`) metrics, the 872 negative-tile check, and the `augmentation_v1`
  checkpoint weights are therefore unavailable locally.

### Aggregate comparison (held-out development validation, 2,719 tiles, 2,446 boxes)

| Metric | Baseline (`baseline_256_seed42`) | Augmentation v1 (`augmentation_v1_seed42`, rounded log) | Delta |
|---|---:|---:|---:|
| Precision | 0.52665 | 0.558 | +0.031 |
| Recall | 0.62259 | 0.569 | -0.054 |
| mAP50 | 0.54607 | 0.531 | -0.015 |
| mAP50–95 (primary) | 0.35942 | 0.333 | -0.026 |
| CFCBK AP50 / AP50–95 (43 boxes) | 0.47845 / 0.30064 | 0.524 / 0.314 | +0.046 / +0.013 |
| FCBK AP50 / AP50–95 (916 boxes) | 0.39184 / 0.24901 | 0.327 / 0.184 | -0.065 / -0.065 |
| Zigzag AP50 / AP50–95 (1,487 boxes) | 0.76792 / 0.52863 | 0.740 / 0.501 | -0.028 / -0.028 |

Decision: `augmentation_v1` is a documented negative result on this split
(`mAP50-95` dropped by `0.0264`, driven mainly by FCBK). Retain
`baseline_256_seed42` (`4a0fa3f7...`) as the selected reference model. Remaining
GPU-intensive ablations (512 px, `yolo11s-obb`, imbalance treatment, alternative
detector, multi-seed) are deferred unless free GPU quota is renewed (e.g. Kaggle).
