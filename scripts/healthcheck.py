from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


REQUIRED_PATHS = [
    Path("MASTER_PLAN.md"),
    Path("app/main.py"),
    Path("evaluation/golden_dataset.json"),
    Path("docs/architecture.md"),
]

REQUIRED_MODULES = [
    "app.bootstrap",
    "app.ai_models.yolov8",
    "app.analytics.engine",
    "app.components.hybrid_retriever",
    "app.routes.analytics",
    "app.routes.media",
    "app.routes.vision",
    "app.repository",
    "app.services.analytics",
    "app.services.assistant",
    "app.services.capture",
    "app.services.media",
    "app.services.parking",
    "app.services.semantic_cache",
    "app.services.vision_pipeline",
    "app.services.query_router",
    "app.tracking.bytetrack",
    "app.websocket.manager",
    "app.vision.frame_analyzer",
    "app.vision.model_profiles",
    "app.vision.occupancy",
    "app.vision.video_processor",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    missing_paths = [str(path) for path in REQUIRED_PATHS if not path.exists()]
    if missing_paths:
        raise SystemExit(f"Missing required paths: {', '.join(missing_paths)}")

    for module in REQUIRED_MODULES:
        importlib.import_module(module)

    mode = "local" if args.local_only else "full"
    print(f"Healthcheck passed in {mode} mode.")


if __name__ == "__main__":
    main()
