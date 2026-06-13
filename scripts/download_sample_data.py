from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402


DEFAULT_KAGGLE_DATASET = "muhwira/parking-lot-video-testing"
DEFAULT_KAGGLE_VIDEO_FILE = "video1.mp4"
DEFAULT_DIRECT_SOURCE_LABEL = "User-provided sample parking dataset"
DEFAULT_DIRECT_LICENSE = "See source license"
KAGGLE_CACHE_DIR = PROJECT_ROOT / "data/external/kaggle"

VIDEO_PATH = PROJECT_ROOT / "data/raw/site-main/daylight_overhead.mp4"
IMAGE_PATH = PROJECT_ROOT / "data/raw/site-main/daylight_overhead_reference.jpg"
POSITIONS_PATH = PROJECT_ROOT / "data/external/CarParkPos"
SOURCE_PATH = PROJECT_ROOT / "data/external/SAMPLE_DATA_SOURCE.txt"
LAYOUT_PATH = PROJECT_ROOT / "data/index_config/site-main-layout.json"

SOURCE_IMAGE_WIDTH = 2560
SOURCE_IMAGE_HEIGHT = 1440
PARKING_WIDTH = 78
PARKING_HEIGHT = 28
PARKING_OFFSET_X = 3
PARKING_OFFSET_Y = 3
PARKING_PITCH_Y = 43
LAYOUT_VERSION = "layout-main-v10-curated-stall-polygons"
CALIBRATION_VERSION = "calibration-main-v10-curated-stall-polygons"
SUPPRESSED_SLOT_IDS = {
    "P-101",
    "P-102",
    "P-103",
    "P-104",
    "P-128",
    "P-129",
    "P-130",
    "P-155",
    "P-183",
    "P-207",
    "P-209",
    "P-230",
    "P-231",
    "P-240",
    "P-300",
    "P-309",
    "P-324",
    "P-333",
    "P-371",
    "P-372",
}


@dataclass(frozen=True)
class RowSpec:
    zone_id: str
    x: int
    y_start: int
    y_end: int
    skip_ranges: tuple[tuple[int, int], ...] = ()


# Source-image coordinates for the full visible lot. These are calibration inputs, not
# detections: production deployments should replace them with site-specific polygons.
FULL_LOT_ROWS: tuple[RowSpec, ...] = (
    RowSpec("west-outer", 91, 520, 740),
    RowSpec("west-outer", 91, 870, 1400),
    RowSpec("west-inner", 211, 190, 740),
    RowSpec("west-inner", 211, 870, 1400),
    RowSpec("west-center-a", 421, 190, 790),
    RowSpec("west-center-a", 421, 870, 1400),
    RowSpec("west-center-b", 531, 177, 790),
    RowSpec("west-center-b", 531, 870, 1400),
    RowSpec("midwest-a", 720, 175, 790, ((500, 555),)),
    RowSpec("midwest-a", 720, 870, 1400),
    RowSpec("midwest-b", 810, 175, 790, ((500, 555),)),
    RowSpec("midwest-b", 810, 870, 1400),
    RowSpec("middle-a", 1030, 190, 780),
    RowSpec("middle-a", 1030, 860, 1420),
    RowSpec("middle-b", 1130, 190, 780),
    RowSpec("middle-b", 1130, 860, 1290),
    RowSpec("mideast-a", 1335, 140, 650),
    RowSpec("mideast-a", 1335, 760, 1220),
    RowSpec("mideast-b", 1435, 140, 650),
    RowSpec("mideast-b", 1435, 760, 1220),
    RowSpec("east-center-a", 1640, 190, 650),
    RowSpec("east-center-a", 1640, 740, 1220),
    RowSpec("east-center-b", 1735, 190, 650),
    RowSpec("east-center-b", 1735, 740, 1220),
    RowSpec("east-a", 1940, 140, 650),
    RowSpec("east-a", 1940, 740, 1220),
    RowSpec("east-b", 2035, 140, 650),
    RowSpec("east-b", 2035, 740, 1220),
    RowSpec("far-east-a", 2250, 190, 650),
    RowSpec("far-east-a", 2250, 740, 1220),
    RowSpec("far-east-b", 2375, 190, 650),
    RowSpec("far-east-b", 2375, 740, 1220),
)


# The visible right-side blocks have a real mid-island bridge row that the
# coarse row generator missed. Appending these keeps existing P-IDs stable.
BRIDGE_ROWS: tuple[RowSpec, ...] = (
    RowSpec("mideast-a-bridge", 1335, 656, 656),
    RowSpec("mideast-b-bridge", 1435, 656, 656),
    RowSpec("east-center-a-bridge", 1640, 656, 656),
    RowSpec("east-center-b-bridge", 1735, 656, 656),
    RowSpec("east-a-bridge", 1940, 656, 656),
    RowSpec("east-b-bridge", 2035, 656, 656),
    RowSpec("far-east-a-bridge", 2250, 656, 656),
    RowSpec("far-east-b-bridge", 2375, 656, 656),
)


MISSED_VISIBLE_ROWS: tuple[RowSpec, ...] = (
    RowSpec("midwest-a-north-cap", 720, 132, 132),
)


def write_text_file(path: Path, content: str, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        print(f"exists: {path}")
        return
    path.write_text(content, encoding="utf-8")
    print(f"wrote: {path}")


def write_positions_file(positions: list[tuple[str, int, int]], force: bool) -> None:
    content = "\n".join(f"{x},{y}" for _, x, y in positions) + "\n"
    write_text_file(POSITIONS_PATH, content, force=force)


def download_url(url: str, destination: Path, force: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"exists: {destination}")
        return
    print(f"download: {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        destination.write_bytes(response.read())
    print(f"wrote: {destination}")


def copy_local_file(source_path: Path, destination: Path, force: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"exists: {destination}")
        return
    shutil.copy2(source_path, destination)
    print(f"wrote: {destination}")


def acquire_source(source: str | None, destination: Path, force: bool, label: str) -> None:
    if destination.exists() and not force:
        print(f"exists: {destination}")
        return
    if not source:
        raise ValueError(
            f"Missing {label} source. Provide --{label}-url or place the file at {destination}."
        )
    if source.startswith("http://") or source.startswith("https://"):
        download_url(source, destination, force=force)
        return
    if source.startswith("file://"):
        source_path = Path(source[7:]).expanduser()
        if not source_path.exists():
            raise ValueError(f"{label} source not found at {source_path}")
        copy_local_file(source_path, destination, force=force)
        return
    source_path = Path(source).expanduser()
    if source_path.exists():
        copy_local_file(source_path, destination, force=force)
        return
    raise ValueError(f"Unsupported {label} source: {source}")


def normalize_source_value(source: str | None, fallback: Path) -> str:
    if not source:
        return f"file://{fallback}"
    if source.startswith("http://") or source.startswith("https://") or source.startswith("file://"):
        return source
    return f"file://{Path(source).expanduser().resolve()}"


def kaggle_download(dataset: str, filename: str, destination: Path, force: bool) -> None:
    if destination.exists() and not force:
        print(f"exists: {destination}")
        return
    KAGGLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-f",
        filename,
        "-p",
        str(KAGGLE_CACHE_DIR),
        "--unzip",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError(
            "Kaggle download failed. Ensure the kaggle CLI is installed and configured."
            f"\nCommand: {' '.join(command)}\n{result.stderr.strip()}"
        )
    candidate = KAGGLE_CACHE_DIR / filename
    if not candidate.exists():
        matches = list(KAGGLE_CACHE_DIR.rglob(filename))
        if not matches:
            raise ValueError(f"Downloaded Kaggle file not found: {filename}")
        candidate = matches[0]
    copy_local_file(candidate, destination, force=True)


def extract_reference_frame(video_path: Path, destination: Path, force: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"exists: {destination}")
        return
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video to extract frame: {video_path}")
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError(f"Could not read frame from video: {video_path}")
        if not cv2.imwrite(str(destination), frame):
            raise ValueError(f"Could not write reference image: {destination}")
    finally:
        capture.release()
    print(f"wrote: {destination}")


def video_dimensions(path: Path) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open downloaded video: {path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions for {path}: {width}x{height}")
        return width, height
    finally:
        capture.release()


def build_layout(
    video_width: int, video_height: int, source: dict[str, str]
) -> dict[str, Any]:
    scale_x = video_width / SOURCE_IMAGE_WIDTH
    scale_y = video_height / SOURCE_IMAGE_HEIGHT
    slot_width = PARKING_WIDTH * scale_x
    slot_height = PARKING_HEIGHT * scale_y

    slots = []
    calibrated_positions = full_lot_positions()
    for index, (zone_id, x, y) in enumerate(calibrated_positions, start=1):
        slot_id = f"P-{index:03d}"
        active = slot_id not in SUPPRESSED_SLOT_IDS
        left = (x + PARKING_OFFSET_X) * scale_x
        top = (y + PARKING_OFFSET_Y) * scale_y
        right = left + slot_width
        bottom = top + slot_height
        slots.append(
            {
                "id": slot_id,
                "site_id": "site-main",
                "zone_id": zone_id,
                "polygon": {
                    "points": [
                        {"x": round(left, 2), "y": round(top, 2)},
                        {"x": round(right, 2), "y": round(top, 2)},
                        {"x": round(right, 2), "y": round(bottom, 2)},
                        {"x": round(left, 2), "y": round(bottom, 2)},
                    ]
                },
                "slot_type": "standard" if active else "suppressed-edge",
                "layout_version": LAYOUT_VERSION,
                "active": active,
            }
        )

    return {
        "schema_version": "1.0",
        "source": source,
        "camera": {
            "id": "cam-overhead-01",
            "name": "Primary Overhead Camera",
            "site_id": "site-main",
            "stream_uri": "file://data/raw/site-main/daylight_overhead.mp4",
            "calibration_version": CALIBRATION_VERSION,
            "frame_width": video_width,
            "frame_height": video_height,
            "reference_image_uri": "/data/raw/site-main/daylight_overhead_reference.jpg",
            "enabled": True,
        },
        "slots": slots,
    }


def full_lot_positions() -> list[tuple[str, int, int]]:
    positions: list[tuple[str, int, int]] = []
    for row in FULL_LOT_ROWS + BRIDGE_ROWS + MISSED_VISIBLE_ROWS:
        y = row.y_start
        while y <= row.y_end:
            if not any(start <= y <= end for start, end in row.skip_ranges):
                positions.append((row.zone_id, row.x, y))
            y += PARKING_PITCH_Y
    return positions


def write_source_note(
    source_label: str,
    video_source: str,
    image_source: str,
    positions_source: str,
    license_source: str,
) -> None:
    SOURCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_PATH.write_text(
        "\n".join(
            [
                f"Source dataset: {source_label}",
                f"Source video: {video_source}",
                f"Source image: {image_source}",
                f"Source positions: {positions_source}",
                f"License: {license_source}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-url", help="HTTP(S) URL or local path to the sample video")
    parser.add_argument("--image-url", help="HTTP(S) URL or local path to the reference image")
    parser.add_argument("--positions-url", help="Optional HTTP(S) URL or local path to slot positions")
    parser.add_argument("--kaggle-dataset", help="Kaggle dataset slug (owner/dataset)")
    parser.add_argument("--kaggle-video-file", help="Video filename inside the Kaggle dataset")
    parser.add_argument("--kaggle-image-file", help="Image filename inside the Kaggle dataset")
    parser.add_argument("--kaggle-positions-file", help="Positions filename inside the Kaggle dataset")
    parser.add_argument("--source-label", help="Label for the sample dataset")
    parser.add_argument("--license-url", help="License or citation URL")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    use_kaggle = any(
        [
            args.kaggle_dataset,
            args.kaggle_video_file,
            args.kaggle_image_file,
            args.kaggle_positions_file,
        ]
    ) or not (args.video_url or args.image_url or args.positions_url)

    if use_kaggle:
        dataset = args.kaggle_dataset or DEFAULT_KAGGLE_DATASET
        video_file = args.kaggle_video_file or DEFAULT_KAGGLE_VIDEO_FILE
        kaggle_download(dataset, video_file, VIDEO_PATH, force=args.force)
        video_source = f"kaggle://{dataset}/{video_file}"

        if args.kaggle_image_file:
            kaggle_download(dataset, args.kaggle_image_file, IMAGE_PATH, force=args.force)
            image_source = f"kaggle://{dataset}/{args.kaggle_image_file}"
        elif args.image_url:
            acquire_source(args.image_url, IMAGE_PATH, force=args.force, label="image")
            image_source = normalize_source_value(args.image_url, IMAGE_PATH)
        else:
            extract_reference_frame(VIDEO_PATH, IMAGE_PATH, force=args.force)
            image_source = f"extracted from {video_source}"

        if args.kaggle_positions_file:
            kaggle_download(dataset, args.kaggle_positions_file, POSITIONS_PATH, force=args.force)
            positions_source = f"kaggle://{dataset}/{args.kaggle_positions_file}"
        elif args.positions_url:
            acquire_source(args.positions_url, POSITIONS_PATH, force=args.force, label="positions")
            positions_source = normalize_source_value(args.positions_url, POSITIONS_PATH)
        elif POSITIONS_PATH.exists() and not args.force:
            positions_source = f"file://{POSITIONS_PATH}"
        else:
            write_positions_file(full_lot_positions(), force=args.force)
            positions_source = "generated from default slot layout"

        source_label = args.source_label or f"Kaggle dataset: {dataset}"
        license_url = args.license_url or f"https://www.kaggle.com/datasets/{dataset}"
    else:
        if not args.video_url:
            raise ValueError("Missing video source. Provide --video-url or Kaggle options.")
        acquire_source(args.video_url, VIDEO_PATH, force=args.force, label="video")
        video_source = normalize_source_value(args.video_url, VIDEO_PATH)

        if args.image_url:
            acquire_source(args.image_url, IMAGE_PATH, force=args.force, label="image")
            image_source = normalize_source_value(args.image_url, IMAGE_PATH)
        else:
            extract_reference_frame(VIDEO_PATH, IMAGE_PATH, force=args.force)
            image_source = f"extracted from {video_source}"

        if args.positions_url:
            acquire_source(args.positions_url, POSITIONS_PATH, force=args.force, label="positions")
            positions_source = normalize_source_value(args.positions_url, POSITIONS_PATH)
        elif POSITIONS_PATH.exists() and not args.force:
            positions_source = f"file://{POSITIONS_PATH}"
        else:
            write_positions_file(full_lot_positions(), force=args.force)
            positions_source = "generated from default slot layout"

        source_label = args.source_label or DEFAULT_DIRECT_SOURCE_LABEL
        license_url = args.license_url or DEFAULT_DIRECT_LICENSE

    write_source_note(
        source_label=source_label,
        video_source=video_source,
        image_source=image_source,
        positions_source=positions_source,
        license_source=license_url,
    )

    width, height = video_dimensions(VIDEO_PATH)
    source_meta = {
        "dataset": source_label,
        "video": video_source,
        "image": image_source,
        "positions": positions_source,
        "license": license_url,
    }
    layout = build_layout(video_width=width, video_height=height, source=source_meta)
    LAYOUT_PATH.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    print(f"layout slots: {len(layout['slots'])}")
    print(f"layout: {LAYOUT_PATH}")


if __name__ == "__main__":
    main()
