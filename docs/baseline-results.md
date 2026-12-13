# First full baseline: measured development validation

Evidence: user-run saved notebook outputs from Steps 6–8. Exact metric JSON was
extracted to `artifacts/baseline_review/validation_metrics_from_notebook.json`.
No final test content was accessed.

YOLO11n-OBB, input 256, seed 42, original pretrained initialisation, no augmentation,
19,302 training tiles and 2,719 state-held-out validation tiles (Haryana + Gujarat).
The run stopped normally after 24 epochs because patience 20 expired; the best
checkpoint was from epoch 4. Reported training duration: 0.869 hours, about 52 minutes.

Framework aggregate metrics from explicit best-checkpoint validation:

| Metric | Value |
| --- | ---: |
| Precision | 0.52665 |
| Recall | 0.62259 |
| mAP50 | 0.54607 |
| mAP50-95 | 0.35942 |

| Class | Validation boxes | Precision (rounded log) | Recall (rounded log) | AP50 | AP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CFCBK | 43 | 0.649 | 0.388 | 0.47845 | 0.30064 |
| FCBK | 916 | 0.303 | 0.665 | 0.39184 | 0.24901 |
| Zigzag | 1,487 | 0.628 | 0.815 | 0.76792 | 0.52863 |

Validation contains 872 negative tiles. Metrics are framework fitted-rectangle
metrics, not original-quadrilateral polygon mAP. Framework P/R aggregation and
its selected operating point must not be mistaken for manually audited pooled
site-level precision or a fixed deployed threshold. CFCBK AP has only 43 labelled
boxes and should be interpreted with that limited support visible.

Recorded T4 validation timings: preprocessing approximately 0.238 ms/image,
model inference 1.219 ms/image and postprocessing 2.747 ms/image. These exclude
the complete imagery acquisition, tiling, database and map pipeline; they are
not end-to-end monitoring latency. Batch size was 32, not single-image latency.

## Interpretation and review gate

The baseline and aggregate validation run are complete. The earlier 97.9% mAP50
diagnostic was training-subset memorisation and must not replace this 54.6%
development validation result. Zigzag is the strongest class; FCBK false positives
and CFCBK recall need investigation. Falling training losses and an early best
validation checkpoint are consistent with overfitting/domain shift, but do not
establish their cause.

The saved notebook text has not yet supplied the full baseline curves or failure
images for visual review. Steps 7a and 7b now display those plots and evaluate
Haryana/Gujarat separately with explicit class support. They have been prepared
and syntax-checked, but no regional scores are claimed yet. Do not start a new
training run merely by increasing epochs or changing multiple parameters.

Step 8 created `baseline_outputs.zip` and `baseline_metadata.zip` on the remote
runtime. Their creation messages do not prove they were downloaded to the laptop;
no copies are currently in the local workspace. Preserve both archives before
disconnecting, and rerun Step 8 after regional evaluation to include its outputs.

Phase 3 is in its review step. Phase 4 experiments and final Bihar test evaluation
have not started. Next choose controlled experiments from observed failure types
and regional results. Keep initial weights, splits and the baseline checkpoint
fixed as reference artifacts.

## Completed regional and visual review

The user ran Steps 7a–7b. Actual curves, the normalised confusion matrix and the
first label/prediction batch were inspected from saved notebook outputs.
Exact regional JSON is preserved in
`artifacts/baseline_review/regional_validation_metrics_from_notebook.json`.

| Validation state | Tiles | No-box tiles | CFCBK AP50 (boxes) | FCBK AP50 (boxes) | Zigzag AP50 (boxes) | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gujarat | 1,597 | 872 | 0.5622 (43) | 0.6174 (815) | 0.0860 (29) | 0.4219 | 0.2639 |
| Haryana | 1,122 | 0 | Not assessable (0) | 0.0547 (101) | 0.8823 (1,458) | 0.4685 | 0.3269 |

Pooled AP is not a weighted average of regional AP: pooled predictions are ranked
together and the supported class sets differ. Preserve aggregate and regional
results separately. Gujarat's Zigzag estimate is based on only 29 boxes and
CFCBK on 43; Haryana contains no CFCBK ground truth. The lack of negative Haryana
tiles limits background-rejection assessment in that state.

The curves show declining training losses while validation AP peaks early and
validation classification loss worsens afterward. This supports investigating
overfitting and regional appearance/class differences; it does not prove which
mechanism dominates. The confusion matrix shows class confusion and unmatched
detections. The inspected batch includes missed labels and Zigzag predictions
without corresponding annotations. These are errors relative to the provided
labels, not field-verified statements about the physical structures.

Phase 3's model/evaluation review is complete as a reference baseline. Checkpoint
preservation outside the temporary Colab runtime is still unverified: local
copies of the two output archives have not been found. Download and keep them
before disconnecting. Exact benchmark georeferencing and the final Bihar test
remain unresolved/protected respectively; neither is represented as completed.

## Proposed Phase 4 entry point

The first proposed comparison is a mild flip/colour augmentation recipe at the
same model, 256 input, split, seed and full-training optimiser settings. The
concrete recipe is in `configs/experiments/augmentation_v1.json`. It is proposed,
not executed. The model starts from original pretrained weights, preserving the
baseline. This is a recipe-level comparison, not proof of each transform's effect.

Assess aggregate mAP50-95 together with class/state performance and negative-tile
errors at a declared confidence threshold. More epochs alone are not the next
experiment. Additional planned comparisons remain input size, model size,
imbalance handling and one alternative detector, followed by repeat-seed checks
as compute permits. No Phase 4 results or final-test scores are claimed.
