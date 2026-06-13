# Slot occupancy training and evaluation

The optional `slot-texture-v1` classifier uses OpenCV on a CPU. It maps a calibrated
quadrilateral to a 32 × 32 image, then computes 48 features from brightness, saturation,
local gradients and contrast. Its score is the fraction of 64 trees voting occupied.
Treat it as a decision score, not a calibrated probability. The classifier estimates
occupancy only. YOLO can still supply boxes and illegal-parking candidates.

**Validate on the target camera before enabling the model.** The full test set passed
the example aggregate thresholds, but rainy UFPR04 missed both. The separate
camera holdouts also show a substantial drop in performance.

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
| Slot forest on later dates at known cameras | **98.48%** | **0.69%** | **1.16%** | **1.36%** | **5.42** |

The forest trained on 421,390 labeled slots from 7,283 frames across 59 camera-days.
Validation covered 130,170 labeled slots from 2,354 frames across 20 camera-days
and scored 98.62% F1. The tested artifact ID was `slot-texture-v1:3a96cb34e8f8d0df`.
Different OpenCV versions can produce different artifacts and decisions.

The forest made 506 false-free and 796 false-occupied decisions. On rainy UFPR04,
48 of 916 occupied stalls were marked free (5.24% false free, 94.77% F1).
On sunny UFPR05, 544 of 6,183 free stalls were marked occupied (8.80% false occupied).
Review these conditions separately before release.

Frame times include scoring and the occupancy engine. Only the detector run includes
YOLO inference. It fell back to visual scoring on 1,474 frames. File I/O, XML parsing,
overlay rendering, API calls and the secondary vision bridge are outside these timings.
These measurements are local and hardware-dependent. They do not establish a streaming SLA.

### Generalization to cameras excluded from training

Each row uses a separate forest fitted on the other two cameras' training dates.
The test dates and labels match the corresponding subset of the comparison above.

| Excluded camera | Labeled slots | F1 | False free | False occupied | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| PUCPR | 82,487 | 88.24% | 5.73% | 5.65% | 9.41% |
| UFPR04 | 24,326 | 94.50% | 3.15% | 1.68% | 4.29% |
| UFPR05 | 35,382 | 95.38% | 0.26% | 15.40% | 7.21% |
| Pooled counts | 142,195 | 91.49% | 3.67% | 6.71% | 7.99% |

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

Train once, then score validation data before running the frozen test comparison.
The training command refuses to replace an existing artifact. Use a new `--output`
path for a second experiment.

```bash
python -m evaluation.train_slot_classifier --output models/slot-forest.yml
python -m evaluation.offline_eval --classifier models/slot-forest.yml \
  --output evaluation/eval_results/validation-forest.json

python -m evaluation.offline_eval --split test \
  --output evaluation/eval_results/test-edge.json
python -m evaluation.offline_eval --split test --detector \
  --output evaluation/eval_results/test-detector.json
python -m evaluation.offline_eval --split test --classifier models/slot-forest.yml \
  --output evaluation/eval_results/test-forest.json
```

The detector comparison needs `.[ai]` and local weights at `YOLO_MODEL_PATH`. It fails
if YOLO cannot load. The edge and classifier evaluations work without those dependencies.
Use `--per-group 5` for a deterministic smoke test of up to five frames per camera
and weather combination. Both tools accept `--manifest PATH`.

To measure transfer, repeat with each of `PUCPR`, `UFPR04` and `UFPR05` as the holdout.

```bash
python -m evaluation.train_slot_classifier --holdout-lot PUCPR \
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
  reports the raw confusion counts for each camera and weather combination.
- Undefined rates are JSON `null` and fail any gate that requires them.

The example below checks each group as well as the aggregate. It writes the report
before exiting with status 1 on a failed gate. On the reference model it flags rainy
UFPR04. Set site-specific limits for false positives and unknowns with
`--max-false-occupied` and `--max-unknown`.

```bash
python -m evaluation.offline_eval --split test --classifier models/slot-forest.yml \
  --min-f1 0.95 --max-false-free 0.02 --gate-by-group \
  --output evaluation/eval_results/test-forest-group-gates.json
```

## Run locally

```bash
SLOT_CLASSIFIER_PATH=models/slot-forest.yml AUTO_ANALYZE_REFERENCE_ON_STARTUP=false \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check `GET /system/pipeline` for the artifact ID. This setting applies to all cameras
in the process. Use it only with validated layouts. Degenerate, non-quadrilateral,
tiny or off-frame stalls are reported as unknown. The camera quality gate also applies.
Unset `SLOT_CLASSIFIER_PATH` and restart to restore detector/edge fusion. Keep model
files under the ignored `models/` directory, outside the web-served data directories.
