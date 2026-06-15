# Slot occupancy training and evaluation

Use the pixel classifiers with camera-specific, calibrated quadrilaterals. Validate on
each target camera before enabling one. All classifiers run on the CPU. The detector
can still provide boxes and illegal-parking candidates.

- `slot-cnn-v4` adds a corner check to the two-view classifier. When a reviewed
  stall leans occupied, a third network sees four copies of the close crop. In each
  copy, pixels reflected from the interior hide one corner. If any view gives a
  strongly free logit (below −4) or a nonfinite result, the stall becomes `unknown`.
  This check can only withhold a call. The third network learns from training crops
  with simulated obstructions. Each batch has a 35% chance of receiving an overlay
  from another crop, preserving the center and label of the target.
- `slot-cnn-v3` uses a second network on a wider crop for stalls that trigger the
  first network's mirror check. The wider crop has six pixels of context per side.
  Its network pools the central feature locations to focus on the target stall.
  If the two reviewed logits fall on opposite sides of the decision center, or the
  wider view is invalid, the result is `unknown`. Otherwise the close view contributes
  60% of the logit and the wider view contributes 40%. Easy cases use only the first
  network. The two networks share neither weights nor live inference buffers.
- `slot-cnn-v2` rectifies the stall and a three-pixel margin into a 32 × 32 BGR crop.
  It canonicalizes vertex order, so the starting corner and winding do not affect the
  prediction. A seven-layer convolutional network scores the crop. If the raw logit is
  within five units of the decision center, it averages that logit with three mirrored
  views. Nearly flat interiors, invalid geometry and nonfinite outputs yield `unknown`.
- `slot-texture-v1` uses 48 statistics of brightness, saturation, gradients and contrast
  on a rectified crop. Its score is the fraction of 64 trees voting occupied.

The CNN models map the reviewed logit `z` to `sigmoid((z - 1) / 4)`. The offset favors
precision and the wider middle band allows abstention. With the default thresholds,
logits below about −1.48 indicate free and above 3.48 indicate occupied. Use these
scores to make decisions. They have no probability calibration guarantee.

## Paired comparison on later dates

All models trained on 421,390 labeled slots from 7,283 frames across 59 camera-days.
Each CNN used 12 epochs, seed 42, PyTorch 2.6.0 on Apple MPS, random translations,
flips, and exposure, contrast and color variations. The validation set contains
130,170 observations from 20 different camera-days. All three CNN variants made three
false-occupied calls there, down from 523. Equal weighting of the two views made
four, so the two-view model uses the 60/40 split selected on validation.

The test set covers a further 21 camera-days. No two splits shared a byte-identical
image. Every model saw the same images and polygons. The single CNN was evaluated
first. Seven of its 11 false positives were consecutive images of one UFPR04 stall
with a neighboring vehicle in the corner. That observation motivated the wider
view and occlusion training. These follow-up experiments reused the benchmark.
A fresh site or time period is needed to confirm the gain.

| Test metric | Forest | Single CNN | Two views | With corner check |
| --- | ---: | ---: | ---: | ---: |
| Correct / all labeled slots | 97.73% | 99.39% | 99.47% | 99.41% |
| Occupied precision | 98.9108% | 99.9849% | 99.9877% | 99.9877% |
| Occupied recall | 98.05% | 99.08% | 99.22% | 99.10% |
| Occupied F1 | 98.48% | 99.53% | 99.60% | 99.54% |
| Free reported occupied | 796 (1.1625%) | 11 (0.0161%) | 9 (0.0131%) | 9 (0.0131%) |
| Occupied reported free | 506 (0.6864%) | 72 (0.0977%) | 62 (0.0841%) | 62 (0.0841%) |
| Unknown | 1,929 (1.3566%) | 779 (0.5478%) | 677 (0.4761%) | 768 (0.5401%) |

Use the two-view model for the reference layout. The optional corner check added
91 abstentions with no fewer false positives on these dates. Its value depends
on the camera and the cost of leaving a stall undecided.

Of the forest's 796 false positives, the two-view classifier corrected 686, deferred
101 and repeated nine. It introduced zero new false positives. It corrected 455 of
506 false-free calls, deferred 30, repeated 21 and introduced 41. False positives
fell **88.4×** and the 0.01% false-positive gate still failed. Repeated images
of a stall are correlated. The two-view model reduced the false-positive count on
18 of 21 camera-days and tied on three. All nine errors occurred on just two days.
Leaving out one day at a time changed the observed reduction from 69.2× to 788×.

The artifacts were `slot-texture-v1:3a96cb34e8f8d0df`, `slot-cnn-v2:9d6c65f6d2c4112e`,
`slot-cnn-v3:c81cc32a578e0b30` and `slot-cnn-v4:3c374682584f1d62`.
Retraining the single CNN and the two-view model from scratch on this machine
reproduced both artifacts byte for byte. The two-view rerun matched every camera-day
and camera/weather count. Other runtimes can produce different weights and decisions.

## Reference run

These results use the local PKLot index, Python 3.13.7, OpenCV 4.13.0, CPU inference
and the default occupancy thresholds. The test split contains 2,779 frames from 21
camera-days. It has 73,721 occupied and 68,474 free observations. The evaluator
excluded 19,905 slots without a known label. The 111 supplemental demo polygons
have no ground truth and are outside this comparison.

| Scoring method | Occupancy F1 | False free | False occupied | Unknown | Median ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenCV visual scoring | 83.05% | 7.80% | 28.25% | 3.96% | 23.95 |
| YOLOv8n with visual fallback | 79.48% | 14.86% | 27.49% | 3.54% | 59.32 |
| Slot forest | 98.48% | 0.69% | 1.16% | 1.36% | 3.32 |
| Single CNN | 99.53% | 0.10% | 0.016% | 0.55% | 8.15 |
| Two views | 99.60% | 0.08% | 0.013% | 0.48% | 8.46 |
| With corner check | 99.54% | 0.08% | 0.013% | 0.54% | 10.56 |

On sunny UFPR05 the forest marked 544 of 6,183 free stalls occupied. The two-view
model marked one. On rainy UFPR04, false-free calls fell from 48 to zero out of 916 occupied
observations. Five occupied observations were undecided with the two-view model.

Frame times include scoring and the occupancy engine. Only the detector run includes
YOLO inference. It fell back to visual scoring on 1,474 frames. File I/O, XML parsing,
overlay rendering, API calls and the secondary vision bridge are outside these timings.
These measurements are local and hardware-dependent. The full runs had different
background loads. For a timing comparison with training stopped, the four classifiers
were warmed up and run in rotating order on 225 validation frames (25 per group)
with four OpenCV threads. Median times were 3.31 ms for the forest, 5.35 ms for
the single CNN, 6.08 ms for two views and 6.83 ms with the corner check. These
timings exclude image decoding and do not establish a streaming SLA.

### Generalization to cameras excluded from training

Each model was refitted on the other two cameras' training dates, then evaluated
only on the excluded camera's test dates. The table pools raw counts across the
three exclusions. Accuracy counts unknowns as errors.

| Excluded camera | Model | Labeled slots | Accuracy | F1 | False free | False occupied | Unknown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PUCPR | Forest | 82,487 | 84.90% | 88.24% | 5.73% | 5.65% | 9.41% |
| PUCPR | Single CNN | 82,487 | 91.48% | 98.63% | 0.04% | 2.39% | 7.27% |
| PUCPR | Two views | 82,487 | 93.96% | 99.43% | 0.03% | 0.88% | 5.57% |
| UFPR04 | Forest | 24,326 | 93.36% | 94.50% | 3.15% | 1.68% | 4.29% |
| UFPR04 | Single CNN | 24,326 | 92.52% | 97.67% | 0.27% | 0.11% | 7.29% |
| UFPR04 | Two views | 24,326 | 95.38% | 97.98% | 0.33% | 0.09% | 4.42% |
| UFPR05 | Forest | 35,382 | 87.05% | 95.38% | 0.26% | 15.40% | 7.21% |
| UFPR05 | Single CNN | 35,382 | 93.70% | 97.38% | 0.28% | 0.69% | 5.87% |
| UFPR05 | Two views | 35,382 | 94.18% | 97.86% | 0.21% | 0.86% | 5.37% |
| Pooled | Forest | 142,195 | 86.88% | 91.49% | 3.67% | 6.71% | 7.99% |
| Pooled | Single CNN | 142,195 | 92.21% | 98.11% | 0.15% | 1.63% | 6.93% |
| Pooled | Two views | 142,195 | 94.26% | 98.74% | 0.13% | 0.72% | 5.33% |

Across holdouts, the two-view model made 495 false-occupied calls, down from 4,593
with the forest. On the UFPR05 holdout it made 110, up from 88 with the single CNN.
The corner check deferred eight of those 110, along with 60 correct decisions on
that camera. Across all three holdouts, it made 487 false-occupied calls with
94.19% accuracy and 5.40% unknown. The false-positive count was unchanged on
the other two cameras.
Validate both error directions and coverage per site. Recheck the polygons after
camera movement, even if the stall IDs stay the same.

## Reproduce the run

Run from the repository root with the project dependencies installed. Use a local
PKLot download that you have permission to use. The indexer accepts the layout
described in the [project README](../README.md). To index an existing local copy
while preserving the reference layout, run

```bash
python scripts/download_pklot_dataset.py --no-download --no-layout
```

The default manifest is `data/processed/pklot/pklot_manifest.jsonl`. Each row needs
`lot_id`, `weather`, `image_path` and an adjacent `xml_path`. Paths resolve from
the working directory. For each camera the loader sorts distinct image dates and
cuts at 60% and 80% of the days, rounded down. It uses the filename timestamp since
some PKLot folders have incorrect dates. A camera needs at least three distinct days.
All weather groups for a camera-day stay in the same split.

The optional `train` extra installs PyTorch and ONNX. The trainer automatically
selects CUDA, MPS or CPU. Use `--device cpu` to override it. It verifies the ONNX
graph and compares the exported OpenCV logits with PyTorch before publishing the
artifact. The trainer refuses to overwrite an existing file. It trains the networks
in sequence, so only one full set of crops needs to fit in memory at a time.
Use `--model multiscale` for two views. The `robust` variant adds the optional
corner check. The full comparison below trains each variant independently.

```bash
python -m pip install -e ".[train]"
python -m evaluation.train_slot_classifier --model forest
python -m evaluation.train_slot_classifier --model cnn
python -m evaluation.train_slot_classifier --model multiscale
python -m evaluation.train_slot_classifier --model robust
python -m evaluation.offline_eval --classifier models/slot-cnn.yml \
  --baseline-classifier models/slot-forest.yml \
  --output evaluation/eval_results/validation-cnn.json
python -m evaluation.offline_eval --classifier models/slot-multiscale.yml \
  --baseline-classifier models/slot-forest.yml \
  --output evaluation/eval_results/validation-multiscale.json
python -m evaluation.offline_eval --classifier models/slot-robust.yml \
  --baseline-classifier models/slot-forest.yml \
  --output evaluation/eval_results/validation-robust.json
```

Use validation to choose settings. Freeze them before the test run.

```bash
python -m evaluation.offline_eval --split test --classifier models/slot-cnn.yml \
  --baseline-classifier models/slot-forest.yml \
  --output evaluation/eval_results/test-cnn.json
python -m evaluation.offline_eval --split test --classifier models/slot-multiscale.yml \
  --baseline-classifier models/slot-forest.yml \
  --output evaluation/eval_results/test-multiscale.json
python -m evaluation.offline_eval --split test --classifier models/slot-robust.yml \
  --baseline-classifier models/slot-forest.yml \
  --output evaluation/eval_results/test-robust.json
python -m evaluation.offline_eval --split test \
  --output evaluation/eval_results/test-edge.json
python -m evaluation.offline_eval --split test --detector \
  --output evaluation/eval_results/test-detector.json
```

The detector comparison needs `.[ai]` and local weights at `YOLO_MODEL_PATH`. It fails
if YOLO cannot load. The edge and classifier evaluations work without those dependencies.
Use `--per-group 5` for a deterministic smoke test of up to five frames per camera
and weather combination. Both tools accept `--manifest PATH`.

To measure transfer, repeat with each of `PUCPR`, `UFPR04` and `UFPR05` as the holdout.

```bash
python -m evaluation.train_slot_classifier --model multiscale --holdout-lot PUCPR \
  --output models/without-PUCPR.yml
python -m evaluation.offline_eval --split test --holdout-lot PUCPR \
  --classifier models/without-PUCPR.yml --output evaluation/eval_results/unseen-PUCPR.json
```

The model stores its feature version and training camera-days. The evaluator rejects
overlap with those days and checks that a requested holdout camera was excluded.
Only geometry and pixels enter the predictor. Labels are used for training and metric
calculation. Each test image starts with a fresh state machine because PKLot images may
be minutes apart. Arrival timing, tracking, dwell and video latency require separate
time-aligned annotations. `golden_dataset.json` contains example video targets only.

## Interpret and gate results

- Occupied is the positive class. Recall includes every labeled occupied slot in its
  denominator, including those whose prediction is unknown.
- False free is the fraction of occupied slots predicted free. False occupied is
  the fraction of free slots predicted occupied.
- Unknown rate measures abstentions across all labeled slots. The evaluator also
  reports the raw confusion counts by camera-day and by camera and weather.
- Strict accuracy divides correct calls by all labeled slots, including unknowns.
  Decision coverage counts all explicit free and occupied calls.
- With `--baseline-classifier`, the comparison separates corrected, deferred, persistent
  and newly introduced errors. Relative error reduction is the decrease in the number
  of errors divided by the baseline count. A zero baseline gives `null`. Read the
  reduction alongside coverage and recall. Baseline inference is outside candidate timing.
- Undefined rates are JSON `null` and fail any gate that requires them.

The following gate checks aggregate results. Add `--gate-by-group` to require each
camera and weather group to pass, too. Tune release criteria to the deployment.
The evaluator writes the report before exiting with status 1 for failed gates.

```bash
python -m evaluation.offline_eval --split test --classifier models/slot-multiscale.yml \
  --min-accuracy 0.99 --min-precision 0.999 --min-recall 0.99 --min-f1 0.99 \
  --max-false-free 0.002 --max-false-occupied 0.0001 --max-unknown 0.0135 \
  --output evaluation/eval_results/test-multiscale-gates.json
```

## Run locally

```bash
SLOT_CLASSIFIER_PATH=models/slot-multiscale.yml AUTO_ANALYZE_REFERENCE_ON_STARTUP=false \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check `GET /system/pipeline` for the artifact ID. This setting applies to all cameras
in the process. Use it only with validated layouts. Degenerate, non-quadrilateral,
tiny or off-frame stalls are reported as unknown. The camera quality gate also applies.
Unset `SLOT_CLASSIFIER_PATH` and restart to restore detector/edge fusion. Keep model
files under the ignored `models/` directory, outside the web-served data directories.
