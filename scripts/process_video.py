from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from app.models import Camera, ObservationBatchRequest, ParkingSlot  # noqa: E402
from app.repository import ParkingRepository  # noqa: E402
from app.services.parking import ParkingService  # noqa: E402
from app.vision.video_processor import (  # noqa: E402
    ObservationSubmitter,
    VideoProcessingConfig,
    VideoProcessor,
)


def api_submitter(api_url: str) -> ObservationSubmitter:
    base_url = api_url.rstrip("/")

    def submit(request: ObservationBatchRequest) -> int:
        response = httpx.post(
            f"{base_url}/observations",
            json=request.model_dump(mode="json"),
            timeout=20.0,
        )
        response.raise_for_status()
        return len(response.json().get("events", []))

    return submit


def load_camera_layout(repository: ParkingRepository, api_url: str, camera_id: str) -> None:
    """Use the server's calibration dimensions as well as its slot polygons."""
    with httpx.Client(base_url=api_url.rstrip("/"), timeout=20.0) as client:
        camera = client.get(f"/cameras/{quote(camera_id, safe='')}").raise_for_status()
        repository.upsert_camera(Camera.model_validate(camera.json()))
        response = client.get("/slots", params={"camera_id": camera_id}).raise_for_status()
        for payload in response.json():
            repository.upsert_slot(ParkingSlot.model_validate(payload))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--camera-id", default=settings.default_camera_id)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--overlay-output",
        type=Path,
        default=None,
        help="Optional path for an annotated MP4 with slot polygons and state labels.",
    )
    parser.add_argument(
        "--snapshot-output",
        type=Path,
        default=Path("data/processed/overlays/latest.jpg"),
        help="Path for the latest annotated frame used by the React dashboard.",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        help="Optional FastAPI base URL. When set, processed observations update the running app.",
    )
    args = parser.parse_args()

    repository = ParkingRepository()
    submitter = None
    if args.api_url:
        load_camera_layout(repository, args.api_url, args.camera_id)
        submitter = api_submitter(args.api_url)
    else:
        repository.load_reference_layout()
    result = VideoProcessor(ParkingService(repository)).process(
        args.video,
        VideoProcessingConfig(
            camera_id=args.camera_id,
            sample_every=max(args.sample_every, 1),
            max_frames=args.max_frames,
            overlay_output=args.overlay_output,
            snapshot_output=args.snapshot_output,
        ),
        submit_observations=submitter,
    )
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
