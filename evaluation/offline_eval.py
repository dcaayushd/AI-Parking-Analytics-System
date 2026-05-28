from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(manifest: dict[str, Any]) -> dict[str, Any]:
    samples = manifest.get("samples", [])
    expected_f1 = [
        sample.get("expected", {}).get("occupancy_f1_min", 0.0)
        for sample in samples
    ]
    return {
        "dataset_version": manifest.get("version"),
        "sample_count": len(samples),
        "target_occupancy_f1_mean": mean(expected_f1) if expected_f1 else 0.0,
        "status": "ready_for_dataset",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("evaluation/golden_dataset.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/eval_results/latest.json"),
    )
    args = parser.parse_args()

    result = evaluate(load_manifest(args.manifest))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
