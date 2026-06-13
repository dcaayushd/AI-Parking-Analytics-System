"""Deterministic, camera-day-disjoint PKLot samples from the downloader's JSONL index."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from app.vision.pklot import PKLotAnnotation, parse_pklot_xml


@dataclass(frozen=True)
class Sample:
    lot: str
    weather: str
    day: str
    image: Path
    xml: Path

    @property
    def camera_day(self) -> str:
        return f"{self.lot}/{self.day}"

    def read(self) -> tuple[np.ndarray, PKLotAnnotation]:
        frame = cv2.imread(str(self.image))
        if frame is None:
            raise ValueError(f"Unreadable PKLot image: {self.image}")
        annotation = parse_pklot_xml(self.xml, image_path=self.image)
        if annotation.lot_id != self.lot or not annotation.spaces:
            raise ValueError(f"Invalid or mismatched PKLot annotation: {self.xml}")
        return frame, annotation


def select_samples(
    manifest: Path, split: str, per_group: int | None = None, holdout_lot: str | None = None
) -> list[Sample]:
    """Split each camera chronologically, then subsample uniformly within weather groups."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Invalid dataset split: {split}")
    if per_group is not None and per_group < 1:
        raise ValueError("per_group must be positive")

    records: list[Sample] = []
    dates: dict[str, set[str]] = defaultdict(set)
    seen: set[Path] = set()
    with manifest.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                image, xml = Path(row["image_path"]), Path(row["xml_path"])
                # Two original PKLot directories have incorrect date names.
                # Use the image timestamp, shared by the matching XML.
                day = date.fromisoformat(image.stem.split("_")[0]).isoformat()
                if image.with_suffix(".xml") != xml or image in seen:
                    raise ValueError("duplicate image or mismatched XML")
                sample = Sample(row["lot_id"], row["weather"], day, image, xml)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid PKLot record {manifest}:{line_number}: {exc}") from exc
            seen.add(image)
            dates[sample.lot].add(sample.day)
            records.append(sample)

    if holdout_lot is not None and holdout_lot not in dates:
        raise ValueError(f"Unknown holdout lot: {holdout_lot}")
    selected: dict[str, set[str]] = {}
    for lot, days in dates.items():
        if len(days) < 3:
            raise ValueError(f"{lot} needs at least three capture days for disjoint splits")
        ordered = sorted(days)
        a = len(days) * 3 // 5
        b = len(days) * 4 // 5
        partitions = {"train": ordered[:a], "validation": ordered[a:b], "test": ordered[b:]}
        selected[lot] = set(partitions[split])

    groups: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    for sample in records:
        if holdout_lot is not None:
            if split == "train" and sample.lot == holdout_lot:
                continue
            if split != "train" and sample.lot != holdout_lot:
                continue
        if sample.day in selected[sample.lot]:
            groups[sample.lot, sample.weather].append(sample)

    result: list[Sample] = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda item: item.image.name)
        count = min(len(group), per_group or len(group))
        result.extend(group[(2 * i + 1) * len(group) // (2 * count)] for i in range(count))
    if not result:
        raise ValueError("No samples in PKLot manifest")
    return result
