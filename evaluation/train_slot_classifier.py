"""Train a slot classifier on calibrated PKLot pixels for CPU inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from app.config import settings
from app.vision.pklot import slots_from_pklot_annotation
from app.vision.slot_classifier import (
    CNN_VERSION,
    FEATURE_VERSION,
    MULTISCALE_VERSION,
    ROBUST_VERSION,
    SlotClassifier,
    SlotCNN,
    SlotNetwork,
    slot_features,
)
from app.vision.slot_patches import SLOT_MARGIN, WIDE_MARGIN, slot_patches
from evaluation.pklot_dataset import Sample, select_samples


MODEL_VERSIONS = {
    "forest": FEATURE_VERSION,
    "cnn": CNN_VERSION,
    "multiscale": MULTISCALE_VERSION,
    "robust": ROBUST_VERSION,
}


def _training_rows(samples: list[Sample], margin: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    days: set[str] = set()
    for sample in samples:
        frame, annotation = sample.read()
        slots = slots_from_pklot_annotation(annotation)
        if margin:
            indices, batch = slot_patches(frame, slots, margin=margin)
        else:
            indices, batch = slot_features(frame, slots)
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
    return np.concatenate(features), np.asarray(labels, dtype=np.int32), sorted(days)


def _forest(features: np.ndarray, labels: np.ndarray) -> cv2.ml.RTrees:
    cv2.setRNGSeed(42)
    forest = cv2.ml.RTrees.create()
    forest.setMaxDepth(14)
    forest.setMinSampleCount(12)
    forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 64, 0))
    if not forest.train(features, cv2.ml.ROW_SAMPLE, labels):
        raise ValueError("Slot classifier training failed")
    return forest


def _check_export(
    name: str, network: SlotNetwork | None, probes: np.ndarray, expected: np.ndarray
) -> None:
    if network is None or not np.allclose(network.logits(probes), expected, atol=1e-4, rtol=1e-4):
        raise ValueError(f"Exported {name} classifier disagrees with training runtime")


def train(
    samples: list[Sample], output: Path, *, model: str = "forest", device: str = "auto"
) -> SlotClassifier:
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a new --output path.")
    if model not in MODEL_VERSIONS:
        raise ValueError(f"Unsupported model: {model}")
    export = context_export = occlusion_export = None
    if model == "forest":
        features, labels, days = _training_rows(samples, 0)
    else:
        try:
            from evaluation import slot_cnn
        except ImportError as exc:
            raise ValueError("Install the optional .[train] dependencies for CNN training") from exc
        device = slot_cnn.training_device(device)
        features, labels, days = _training_rows(samples, SLOT_MARGIN)
        export = slot_cnn.train_network(features, labels, device)
        if model == "robust":
            occlusion_export = slot_cnn.train_network(features, labels, device, occlusions=True)
        # Keep only the parity probes in memory while training the second view.
        features = features[:16].copy()
        if model in ("multiscale", "robust"):
            wide, wide_labels, wide_days = _training_rows(samples, WIDE_MARGIN)
            days = sorted(set(days).union(wide_days))
            context_export = slot_cnn.train_network(wide, wide_labels, device, wide=True)
            wide = wide[:16].copy()

    # Publish only after the artifact round-trips through the serving loader.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "classifier.yml"
        flags = cv2.FILE_STORAGE_WRITE
        if export is not None:
            flags |= cv2.FILE_STORAGE_BASE64
        storage = cv2.FileStorage(str(path), flags)
        try:
            storage.write("features", MODEL_VERSIONS[model])
            storage.write("training_days", days)
            storage.write("training_slots", len(labels))
            storage.write("opencv_version", cv2.__version__)
            if export is None:
                _forest(features, labels).write(storage, "model")
            else:
                storage.write("torch_version", export.torch_version)
                storage.write("seed", slot_cnn.SEED)
                storage.write("epochs", slot_cnn.EPOCHS)
                storage.write("batch_size", slot_cnn.BATCH_SIZE)
                storage.write("logit_center", 1.0)
                storage.write("logit_scale", 4.0)
                storage.write("onnx", export.onnx)
                if context_export is not None:
                    storage.write("context_training_slots", len(wide_labels))
                    storage.write("context_onnx", context_export.onnx)
                if occlusion_export is not None:
                    storage.write("occlusion_check", "reflect-corners")
                    storage.write("occlusion_probability", slot_cnn.OCCLUSION_PROBABILITY)
                    storage.write("occlusion_onnx", occlusion_export.onnx)
        finally:
            storage.release()
        classifier = SlotClassifier.load(path)
        if export is not None:
            if not isinstance(classifier, SlotCNN):
                raise ValueError("Exported classifier is not a CNN")
            _check_export("slot", classifier.close, features, export.reference_logits)
            if context_export is not None:
                _check_export("context", classifier.wide, wide, context_export.reference_logits)
            if occlusion_export is not None:
                _check_export(
                    "occlusion", classifier.occlusion, features, occlusion_export.reference_logits
                )
        # Hard linking within the output filesystem atomically refuses a concurrent overwrite.
        output.hardlink_to(path)
    print(f"Trained {classifier.version} on {len(labels)} slots from {len(days)} camera-days")
    return classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(settings.pklot_manifest_path))
    parser.add_argument("--model", choices=MODEL_VERSIONS, default="forest")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Training device for CNN models",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--per-group", type=int, help="Limit frames per camera/weather group")
    parser.add_argument("--holdout-lot", help="Exclude an entire camera from training")
    args = parser.parse_args()
    if args.model == "forest" and args.device != "auto":
        parser.error("--device is only available for CNN training")
    output = args.output or Path(f"models/slot-{args.model}.yml")
    try:
        samples = select_samples(args.manifest, "train", args.per_group, args.holdout_lot)
        train(samples, output, model=args.model, device=args.device)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
