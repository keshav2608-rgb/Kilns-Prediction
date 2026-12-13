# First GPU diagnostic review

Evidence: saved outputs in `notebooks/02_baseline_gpu.ipynb`. This is an actual
user-executed run, not a locally executed GPU run or a held-out evaluation.

- Runtime: Tesla T4; Python 3.13.18; torch 2.8.0+cu128; Ultralytics 8.3.228.
- Archive SHA256: `e178abd10180a95b47dfaa87a4034ab6f78bf5deb61de74812d6a29018bcd37f`.
- Pretrained weight SHA256: `b62898ebf38940ca4df323863e45ee9d84a1a46d5d11ebdde529fb33aa9f3a32`.
- Source quadrilateral/OpenCV rectangle conversion check passed on the GPU runtime.
- Diagnostic: 100 epochs, 16 training images, 23 boxes, batch 8, native input 128.
- Saved full-baseline cell had `RUN_BASELINE=False` and printed that it did not start.

Best-checkpoint diagnostic validation, rounded as printed by the trainer:

| Scope | Boxes | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 23 | 0.714 | 0.506 | 0.589 | 0.445 |
| CFCBK | 4 | 1.000 | 0.497 | 0.537 | 0.353 |
| FCBK | 12 | 0.559 | 0.216 | 0.413 | 0.300 |
| Zigzag | 7 | 0.584 | 0.807 | 0.817 | 0.682 |

These are fitted-rectangle scores on the same tiny subset used for training.
They are not generalisation or final test results. Finishing all cells does not
mean the full baseline has trained. We have not yet inspected the saved curve,
labels or prediction images; textual outputs alone cannot establish alignment.

## Next diagnostic

Do not enable the full baseline yet. The weak memorisation, especially FCBK recall,
needs investigation. The default nominal batch size and minimum warmup iterations
can leave the original tiny diagnostic with few effective optimiser updates.
This is a plausible contributor, not a demonstrated root cause.

The notebook now contains Step 5b: a separate 300-epoch diagnostic with batch and
nominal batch both 16, no warmup, final learning-rate fraction 0.1, and no weight
decay. It starts from the same original pretrained checkpoint, preserves the first
run and displays loss curves plus label/prediction images. The planned full
baseline settings have not changed. No improved results are claimed before it runs.

If it still misses many training boxes, inspect the exact examples and target
processing before trying resizing or a larger detector. Source objects are only
about 5 x 10 pixels at the median; representational limits may matter too.

Sources checked: [trainer accumulation/warmup](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/engine/trainer.py),
[default nominal batch size](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/cfg/default.yaml).

## Second diagnostic completed

The user ran Step 5b. Saved best-checkpoint outputs show approximately precision
0.880, recall 0.745, mAP50 0.842 and mAP50-95 0.748 on the same 16 images / 23 boxes.
FCBK recall is still 0.500. Training box/class losses fall substantially. Curves,
label mosaics and prediction mosaics were extracted from the saved notebook and
visually inspected locally. Several FCBK examples have no visible prediction.
No full-baseline results or final-test results exist yet.

Because multiple optimisation settings changed together, the improvement cannot
be attributed specifically to removing accumulation or warmup.

A local minimum-rectangle/grid calculation using expected strides 8/16/32 found
five FCBK boxes with zero candidate centres at 128-pixel input. Source inspection
confirms that the pinned rotated assigner requires a candidate centre inside the
box. Step 5c now verifies candidate counts with the actual model strides, OpenCV
conversion and pinned assignment implementation, including its separate two-pixel
size filter. This model-specific verification has not yet been run by the user.

The five local geometric cases are `23.1239_87.2930.png`, `23.2740_87.0254.png`,
`25.2257_81.8397.png`, `25.3643_81.4250.png` and `28.4968_78.6783.png`.

Step 5d tests a controlled 256-pixel diagnostic on the identical subset and
optimisation settings, changing only input size. It checks coverage before
training and keeps previous outputs. Resizing adds no satellite information;
it can change candidate assignment and feature-grid coverage. No improvement at
256 is claimed until measured. The full baseline remains disabled.

Sources: [rotated candidate assignment](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/utils/tal.py),
[tiny-target filter](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/utils/loss.py).

## Coverage check and resized diagnostic completed

Saved user-run outputs now confirm five of 23 diagnostic boxes without candidate
centres at 128; zero at 256 and 512. None were removed by the two-pixel filter at
any of those sizes. This confirms the grid-coverage issue for this subset; it
does not measure its frequency on the whole dataset or rule out other causes.

The 256-pixel / 300-epoch diagnostic best checkpoint produced approximately:

| Scope | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| All (23 boxes) | 0.971 | 0.972 | 0.979 | 0.970 |
| CFCBK (4 boxes) | 1.000 | 1.000 | 0.995 | 0.973 |
| FCBK (12 boxes) | 0.970 | 0.917 | 0.947 | 0.940 |
| Zigzag (7 boxes) | 0.944 | 1.000 | 0.995 | 0.995 |

Curves and prediction mosaics were inspected locally from the saved notebook
outputs. Losses decline, and most earlier missing FCBK cases now have predictions.
Memorisation is strong enough to proceed, with residual errors documented.
These are same-training-subset diagnostic scores, not validation generalisation.

Step 6 is now enabled for the full practical baseline at input 256, with fresh
pretrained weights and the previously planned full-run optimisation settings.
Step 7 validates at the same input size and uses the actual trainer output
directory. No full-baseline results exist at this review point. The change from
native 128 is justified by observed assignment/diagnostic behaviour, not test
performance. A later controlled 128 comparison remains useful but is not claimed
to have been run on the full dataset. Bihar test content remains unopened.
