"""Train a CPU-only OpenCV random forest from calibrated PKLot slots."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from app.config import settings
from app.vision.pklot import slots_from_pklot_annotation
from app.vision.slot_classifier import FEATURE_VERSION, SlotClassifier, slot_features
from evaluation.pklot_dataset import Sample, select_samples


def train(samples: list[Sample], output: Path) -> SlotClassifier:
    features: list[np.ndarray] = []
    labels: list[int] = []
    days: set[str] = set()
    for sample in samples:
        frame, annotation = sample.read()
        indices, batch = slot_features(frame, slots_from_pklot_annotation(annotation))
        known = []
        for row, index in enumerate(indices):
            occupied = annotation.spaces[index].occupied
            if occupied is not None:
                labels.append(int(occupied))
                known.append(row)
        if known:
            features.append(batch[known])
            days.add(sample.camera_day)

    if set(labels) != {0, 1}:
        raise ValueError("Training needs both free and occupied labels")
    cv2.setRNGSeed(42)
    forest = cv2.ml.RTrees.create()
    forest.setMaxDepth(14)
    forest.setMinSampleCount(12)
    forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 64, 0))
    if not forest.train(np.vstack(features), cv2.ml.ROW_SAMPLE, np.asarray(labels, dtype=np.int32)):
        raise ValueError("Slot classifier training failed")

    # Publish only after the artifact round-trips through the serving loader.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "forest.yml"
        storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
        try:
            storage.write("features", FEATURE_VERSION)
            storage.write("training_days", sorted(days))
            storage.write("training_slots", len(labels))
            storage.write("opencv_version", cv2.__version__)
            forest.write(storage, "model")
        finally:
            storage.release()
        classifier = SlotClassifier.load(path)
        path.replace(output)
    print(f"Trained {classifier.version} on {len(labels)} slots from {len(days)} camera-days")
    return classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(settings.pklot_manifest_path))
    parser.add_argument("--output", type=Path, default=Path("models/slot-forest.yml"))
    parser.add_argument("--per-group", type=int, help="Limit frames per camera/weather group")
    parser.add_argument("--holdout-lot", help="Exclude an entire camera from training")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output path.")
    train(select_samples(args.manifest, "train", args.per_group, args.holdout_lot), args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
