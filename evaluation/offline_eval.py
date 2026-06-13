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
from app.vision.frame_analyzer import FrameAnalyzer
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
        return {
            **asdict(self),
            "labeled_slots": occupied + free,
            "occupancy_precision": rate(self.true_occupied, predicted),
            "occupancy_recall": rate(self.true_occupied, occupied),
            "occupancy_f1": rate(2 * self.true_occupied, occupied + predicted),
            "false_free_rate": rate(self.false_free, occupied),
            "false_occupied_rate": rate(self.false_occupied, free),
            "unknown_rate": rate(self.unknown_free + self.unknown_occupied, occupied + free),
        }


def evaluate(
    samples: list[Sample],
    analyzer: FrameAnalyzer,
    detector: YOLOv8VehicleDetector | None = None,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("No samples to evaluate")
    days = {sample.camera_day for sample in samples}
    if analyzer.classifier and days & analyzer.classifier.training_days:
        raise ValueError("Evaluation overlaps the slot classifier's training days")

    timings: list[float] = []
    versions: Counter[str] = Counter()
    overall = Counts()
    groups: dict[str, Counts] = defaultdict(Counts)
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
        # PKLot frames can be minutes or days apart. Do not carry temporal state
        # or seed occupancy from the XML. Only polygons enter the scoring path.
        engine = OccupancyEngine(
            enter_threshold=settings.occupancy_enter_threshold,
            exit_threshold=settings.occupancy_exit_threshold,
        )
        now = datetime.now(timezone.utc)
        predictions = [
            engine.update(
                SlotObservation(score.slot_id, score.occupancy_score, score.quality_score, now)
            ).state
            for score in analysis.scores
        ]
        timings.append((perf_counter() - start) * 1000)
        group = groups[f"{sample.lot}/{sample.weather}"]
        for space, prediction in zip(annotation.spaces, predictions, strict=True):
            overall.add(space.occupied, prediction)
            group.add(space.occupied, prediction)

    metrics = overall.metrics()
    if not metrics["labeled_slots"]:
        raise ValueError("No labeled slots to evaluate")
    return {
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
    }


def check_gates(metrics: dict[str, int | float | None], gates: dict[str, float]) -> list[str]:
    """An undefined denominator cannot certify a gate."""
    failed = []
    for name, threshold in gates.items():
        value = metrics[name]
        if value is None or (value < threshold if name == "occupancy_f1" else value > threshold):
            failed.append(name)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(settings.pklot_manifest_path))
    parser.add_argument("--output", type=Path, default=Path("evaluation/eval_results/latest.json"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--per-group", type=int, help="Limit frames per camera/weather group")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--classifier", type=Path, help="Trained slot forest instead of edge scoring")
    mode.add_argument("--detector", action="store_true", help="Run YOLO plus calibrated fusion")
    parser.add_argument("--holdout-lot", help="Evaluate only this unseen camera")
    parser.add_argument(
        "--gate-by-group", action="store_true", help="Also check every camera/weather group"
    )
    parser.add_argument("--max-false-occupied", type=float)
    parser.add_argument("--min-f1", type=float)
    parser.add_argument("--max-false-free", type=float)
    parser.add_argument("--max-unknown", type=float)
    args = parser.parse_args()

    if args.manifest.suffix == ".json":
        parser.error("Expected PKLot JSONL. The video target manifest contains no predictions.")
    if args.output.resolve() in {
        args.manifest.resolve(),
        args.classifier and args.classifier.resolve(),
    }:
        parser.error("Output must differ from the input files")
    gates = {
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
        if (
            classifier
            and args.holdout_lot
            and any(day.startswith(f"{args.holdout_lot}/") for day in classifier.training_days)
        ):
            raise ValueError("The holdout camera was used for training")
        detector = YOLOv8VehicleDetector() if args.detector else None
        result = evaluate(samples, FrameAnalyzer(classifier=classifier), detector)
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
