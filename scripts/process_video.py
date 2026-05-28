from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.bootstrap import build_context  # noqa: E402
from app.config import settings  # noqa: E402
from app.models import ObservationBatchRequest, ParkingSlot  # noqa: E402
from app.vision.video_processor import VideoProcessingConfig, VideoProcessor  # noqa: E402


def api_submitter(api_url: str):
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


def fetch_server_slots(api_url: str) -> list[ParkingSlot]:
    base_url = api_url.rstrip("/")
    response = httpx.get(f"{base_url}/slots", timeout=20.0)
    response.raise_for_status()
    return [ParkingSlot(**payload) for payload in response.json()]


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

    context = build_context(load_reference=True)
    submitter = api_submitter(args.api_url) if args.api_url else None
    slots_override = fetch_server_slots(args.api_url) if args.api_url else None
    result = VideoProcessor(context.parking).process(
        args.video,
        VideoProcessingConfig(
            camera_id=args.camera_id,
            sample_every=max(args.sample_every, 1),
            max_frames=args.max_frames,
            overlay_output=args.overlay_output,
            snapshot_output=args.snapshot_output,
            slots_override=slots_override,
        ),
        submit_observations=submitter,
    )
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
