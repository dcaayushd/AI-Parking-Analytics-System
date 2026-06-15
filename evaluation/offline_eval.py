"""Evaluate independent PKLot images with production scoring, without annotation replay."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ai_models.yolov8 import YOLOv8VehicleDetector
from app.config import settings
from app.vision.frame_analyzer import FrameAnalysis, FrameAnalyzer
from app.vision.occupancy import OccupancyEngine, SlotObservation, SlotState
from app.vision.pklot import slots_from_pklot_annotation
from app.vision.slot_classifier import SlotClassifier
from evaluation.pklot_dataset import Sample, select_samples


@dataclass
class Counts:
    true_occupied: int = 0
    true_free: int = 0
    false_free: int = 0
    false_occupied: int = 0
    unknown_occupied: int = 0
    unknown_free: int = 0
    unlabeled: int = 0

    def add(self, occupied: bool | None, prediction: SlotState) -> None:
        if occupied is None:
            self.unlabeled += 1
        elif occupied:
            if prediction == SlotState.occupied:
                self.true_occupied += 1
            elif prediction == SlotState.free:
                self.false_free += 1
            else:
                self.unknown_occupied += 1
        elif prediction == SlotState.free:
            self.true_free += 1
        elif prediction == SlotState.occupied:
            self.false_occupied += 1
        else:
            self.unknown_free += 1

    def metrics(self) -> dict[str, int | float | None]:
        def rate(numerator: int, denominator: int) -> float | None:
            return numerator / denominator if denominator else None

        occupied = self.true_occupied + self.false_free + self.unknown_occupied
        free = self.true_free + self.false_occupied + self.unknown_free
        predicted = self.true_occupied + self.false_occupied
        correct = self.true_occupied + self.true_free
        return {
            **asdict(self),
            "labeled_slots": occupied + free,
            # A model cannot improve this by abstaining on difficult examples.
            "strict_accuracy": rate(correct, occupied + free),
            "decision_coverage": rate(
                correct + self.false_free + self.false_occupied, occupied + free
            ),
            "occupancy_precision": rate(self.true_occupied, predicted),
            "occupancy_recall": rate(self.true_occupied, occupied),
            "occupancy_f1": rate(2 * self.true_occupied, occupied + predicted),
            "false_free_rate": rate(self.false_free, occupied),
            "false_occupied_rate": rate(self.false_occupied, free),
            "unknown_rate": rate(self.unknown_free + self.unknown_occupied, occupied + free),
        }


@dataclass
class ErrorChanges:
    """Where the baseline's wrong decisions went, plus newly introduced errors."""

    corrected: int = 0
    deferred: int = 0
    persistent: int = 0
    introduced: int = 0

    def add(self, previous: SlotState, current: SlotState, *, error: SlotState) -> None:
        if previous == error:
            if current == error:
                self.persistent += 1
            elif current in (SlotState.free, SlotState.occupied):
                self.corrected += 1
            else:
                self.deferred += 1
        elif current == error:
            self.introduced += 1

    def relative_reduction(self) -> float | None:
        """Fraction of baseline errors removed, accounting for newly introduced ones."""
        before = self.corrected + self.deferred + self.persistent
        after = self.persistent + self.introduced
        return (before - after) / before if before else None


def _predictions(analysis: FrameAnalysis) -> list[SlotState]:
    # PKLot frames can be minutes or days apart. Never share temporal state
    # between frames or between models.
    engine = OccupancyEngine(
        enter_threshold=settings.occupancy_enter_threshold,
        exit_threshold=settings.occupancy_exit_threshold,
    )
    now = datetime.now(timezone.utc)
    return [
        engine.update(
            SlotObservation(score.slot_id, score.occupancy_score, score.quality_score, now)
        ).state
        for score in analysis.scores
    ]


def evaluate(
    samples: list[Sample],
    analyzer: FrameAnalyzer,
    detector: YOLOv8VehicleDetector | None = None,
    *,
    baseline: SlotClassifier | None = None,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("No samples to evaluate")
    days = {sample.camera_day for sample in samples}
    for model in (analyzer.classifier, baseline):
        if model and days & model.training_days:
            raise ValueError("Evaluation overlaps the slot classifier's training days")

    reference = FrameAnalyzer(classifier=baseline) if baseline else None
    previous = Counts()
    false_occupied = ErrorChanges()
    false_free = ErrorChanges()

    timings: list[float] = []
    versions: Counter[str] = Counter()
    overall = Counts()
    groups: dict[str, Counts] = defaultdict(Counts)
    daily: dict[str, Counts] = defaultdict(Counts)
    for sample in samples:
        frame, annotation = sample.read()
        slots = slots_from_pklot_annotation(annotation)
        start = perf_counter()
        detections = detector.detect_frame(frame) if detector else None
        if detector and detector.load_error is not None:
            raise ValueError(f"Requested detector unavailable: {detector.load_error}")
        analysis = analyzer.analyze(
            frame, slots, detections, detector.model_version if detector else "opencv"
        )
        versions[analysis.model_version] += 1
        predictions = _predictions(analysis)
        timings.append((perf_counter() - start) * 1000)
        group = groups[f"{sample.lot}/{sample.weather}"]
        day = daily[sample.camera_day]
        for space, prediction in zip(annotation.spaces, predictions, strict=True):
            overall.add(space.occupied, prediction)
            group.add(space.occupied, prediction)
            day.add(space.occupied, prediction)

        if reference:
            before = _predictions(reference.analyze(frame, slots))
            for space, old, new in zip(annotation.spaces, before, predictions, strict=True):
                previous.add(space.occupied, old)
                if space.occupied is True:
                    false_free.add(old, new, error=SlotState.free)
                elif space.occupied is False:
                    false_occupied.add(old, new, error=SlotState.occupied)

    metrics = overall.metrics()
    if not metrics["labeled_slots"]:
        raise ValueError("No labeled slots to evaluate")
    result: dict[str, Any] = {
        "status": "evaluated",
        "sample_count": len(samples),
        "camera_days": sorted(days),
        "model_frames": dict(versions),
        "opencv_version": cv2.__version__,
        "enter_threshold": settings.occupancy_enter_threshold,
        "exit_threshold": settings.occupancy_exit_threshold,
        "frame_scoring_ms": {
            f"p{p}": round(float(np.percentile(timings, p)), 3) for p in (50, 95, 99)
        },
        "metrics": metrics,
        "by_camera_weather": {key: counts.metrics() for key, counts in sorted(groups.items())},
        "by_camera_day": {key: counts.metrics() for key, counts in sorted(daily.items())},
    }
    if baseline:
        result["comparison"] = {
            "baseline_version": baseline.version,
            "baseline_metrics": previous.metrics(),
            "false_occupied": asdict(false_occupied),
            "false_free": asdict(false_free),
            "false_occupied_reduction": false_occupied.relative_reduction(),
            "false_free_reduction": false_free.relative_reduction(),
        }
    return result


def check_gates(metrics: dict[str, int | float | None], gates: dict[str, float]) -> list[str]:
    """An undefined denominator cannot certify a gate."""
    failed = []
    for name, threshold in gates.items():
        value = metrics[name]
        minimum = name in {
            "strict_accuracy",
            "occupancy_precision",
            "occupancy_recall",
            "occupancy_f1",
        }
        if value is None or (value < threshold if minimum else value > threshold):
            failed.append(name)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(settings.pklot_manifest_path))
    parser.add_argument("--output", type=Path, default=Path("evaluation/eval_results/latest.json"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--per-group", type=int, help="Limit frames per camera/weather group")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--classifier", type=Path, help="Trained slot forest or CNN")
    mode.add_argument("--detector", action="store_true", help="Run YOLO plus calibrated fusion")
    parser.add_argument(
        "--baseline-classifier", type=Path, help="Compare decisions on the same slots and images"
    )
    parser.add_argument("--holdout-lot", help="Evaluate only this unseen camera")
    parser.add_argument(
        "--gate-by-group", action="store_true", help="Also check every camera/weather group"
    )
    parser.add_argument("--max-false-occupied", type=float)
    parser.add_argument("--min-accuracy", type=float, help="Count all unknowns as incorrect")
    parser.add_argument("--min-precision", type=float)
    parser.add_argument("--min-recall", type=float)
    parser.add_argument("--min-f1", type=float)
    parser.add_argument("--max-false-free", type=float)
    parser.add_argument("--max-unknown", type=float)
    args = parser.parse_args()

    if args.manifest.suffix == ".json":
        parser.error("Expected PKLot JSONL. The video target manifest contains no predictions.")
    if args.output.resolve() in {
        args.manifest.resolve(),
        args.classifier and args.classifier.resolve(),
        args.baseline_classifier and args.baseline_classifier.resolve(),
    }:
        parser.error("Output must differ from the input files")
    gates = {
        "strict_accuracy": args.min_accuracy,
        "occupancy_precision": args.min_precision,
        "occupancy_recall": args.min_recall,
        "occupancy_f1": args.min_f1,
        "false_free_rate": args.max_false_free,
        "false_occupied_rate": args.max_false_occupied,
        "unknown_rate": args.max_unknown,
    }
    if any(v is not None and not 0 <= v <= 1 for v in gates.values()):
        parser.error("Quality gates must lie in [0, 1]")
    try:
        samples = select_samples(args.manifest, args.split, args.per_group, args.holdout_lot)
        classifier = SlotClassifier.load(args.classifier) if args.classifier else None
        baseline = (
            SlotClassifier.load(args.baseline_classifier) if args.baseline_classifier else None
        )
        for model in (classifier, baseline):
            if (
                model
                and args.holdout_lot
                and any(day.startswith(f"{args.holdout_lot}/") for day in model.training_days)
            ):
                raise ValueError("The holdout camera was used for training")
        detector = YOLOv8VehicleDetector() if args.detector else None
        result = evaluate(
            samples, FrameAnalyzer(classifier=classifier), detector, baseline=baseline
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    result["split"] = args.split
    result["per_group"] = args.per_group
    result["gates"] = {k: v for k, v in gates.items() if v is not None}
    result["holdout_lot"] = args.holdout_lot
    result["gate_by_group"] = args.gate_by_group
    failed = check_gates(result["metrics"], result["gates"])
    if args.gate_by_group:
        for group, metrics in result["by_camera_weather"].items():
            failed.extend(f"{group}/{name}" for name in check_gates(metrics, result["gates"]))
    result["failed_gates"] = failed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
