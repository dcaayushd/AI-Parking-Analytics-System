from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.vision.pklot import layout_from_pklot_xml, parse_pklot_xml  # noqa: E402


DEFAULT_DATASET = "blanderbuss/parking-lot-dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/external/kaggle/blanderbuss-parking-lot-dataset"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data/processed/pklot/pklot_manifest.jsonl"
DEFAULT_LAYOUT_PATH = PROJECT_ROOT / "data/index_config/pklot-sample-layout.json"
SOURCE_NOTE_PATH = PROJECT_ROOT / "data/external/PKLOT_DATA_SOURCE.txt"
KNOWN_LOTS = {"PUCPR", "UFPR04", "UFPR05"}


def kaggle_download(dataset: str, output_dir: Path, force: bool) -> None:
    existing_root = find_pklot_root(output_dir)
    if existing_root is not None and not force:
        print(f"exists: {existing_root}")
        return
    if shutil.which("kaggle") is None:
        raise ValueError("Kaggle CLI is not installed. Install and configure `kaggle` first.")

    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(output_dir),
        "--unzip",
    ]
    if force:
        command.append("--force")
    result = subprocess.run(command, text=True)
    if result.returncode != 0:
        raise ValueError(
            "Kaggle download failed. Ensure the Kaggle CLI is authenticated and that "
            f"you can access {dataset}."
        )


def find_pklot_root(output_dir: Path) -> Path | None:
    candidates = [
        output_dir / "PKLot" / "PKLot",
        output_dir / "PKLot",
        output_dir,
    ]
    for candidate in candidates:
        if any((candidate / lot).is_dir() for lot in KNOWN_LOTS):
            return candidate
    for candidate in output_dir.rglob("PKLot"):
        if any((candidate / lot).is_dir() for lot in KNOWN_LOTS):
            return candidate
    return None


def build_manifest(dataset_root: Path, manifest_path: Path, max_files: int | None = None) -> Path:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    xml_files = list(iter_pklot_xml_files(dataset_root))
    if max_files is not None:
        xml_files = xml_files[:max_files]

    with manifest_path.open("w", encoding="utf-8") as handle:
        for xml_path in xml_files:
            annotation = parse_pklot_xml(xml_path)
            record = {
                "xml_path": _relative_or_absolute(xml_path),
                "image_path": (
                    _relative_or_absolute(annotation.image_path)
                    if annotation.image_path is not None
                    else None
                ),
                "lot_id": annotation.lot_id,
                "weather": annotation.weather,
                "capture_date": annotation.capture_date,
                "spaces": len(annotation.spaces),
                "occupied": annotation.occupied_count,
                "free": annotation.free_count,
                "unknown": annotation.unknown_count,
            }
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    print(f"manifest records: {len(xml_files)}")
    print(f"manifest: {manifest_path}")
    return manifest_path


def write_sample_layout(
    dataset_root: Path,
    layout_path: Path,
    dataset: str,
    layout_xml: Path | None = None,
) -> Path:
    xml_path = layout_xml or next(iter(iter_pklot_xml_files(dataset_root)), None)
    if xml_path is None:
        raise ValueError(f"No PKLot XML files found under {dataset_root}")
    layout_path.parent.mkdir(parents=True, exist_ok=True)
    layout = layout_from_pklot_xml(
        xml_path,
        source={
            "dataset": f"Kaggle dataset: {dataset}",
            "dataset_url": f"https://www.kaggle.com/datasets/{dataset}",
            "annotation": _relative_or_absolute(xml_path),
            "license": "Unknown on Kaggle",
        },
    )
    layout_path.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    print(f"sample layout slots: {len(layout['slots'])}")
    print(f"sample layout: {layout_path}")
    return layout_path


def iter_pklot_xml_files(dataset_root: Path) -> Iterator[Path]:
    lot_roots = [dataset_root / lot for lot in sorted(KNOWN_LOTS) if (dataset_root / lot).is_dir()]
    if not lot_roots:
        yield from sorted(dataset_root.rglob("*.xml"))
        return
    for lot_root in lot_roots:
        yield from sorted(lot_root.rglob("*.xml"))


def write_source_note(dataset: str, output_dir: Path, manifest_path: Path | None) -> None:
    SOURCE_NOTE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Source dataset: Kaggle dataset: {dataset}",
        f"Source URL: https://www.kaggle.com/datasets/{dataset}",
        f"Local path: {output_dir}",
        "License: Unknown on Kaggle; verify before redistribution or commercial training.",
    ]
    if manifest_path is not None:
        lines.append(f"Manifest: {manifest_path}")
    SOURCE_NOTE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"source note: {SOURCE_NOTE_PATH}")


def _relative_or_absolute(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and index the PKLot parking-space occupancy dataset from Kaggle."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Kaggle dataset slug")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--layout-output", type=Path, default=DEFAULT_LAYOUT_PATH)
    parser.add_argument("--layout-xml", type=Path, help="Specific XML file to use for sample layout")
    parser.add_argument("--max-files", type=int, help="Limit manifest records for quick local indexing")
    parser.add_argument("--no-download", action="store_true", help="Only index an existing download")
    parser.add_argument("--no-manifest", action="store_true", help="Skip manifest generation")
    parser.add_argument("--no-layout", action="store_true", help="Skip sample layout generation")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser()
    if not args.no_download:
        kaggle_download(args.dataset, output_dir, args.force)

    dataset_root = find_pklot_root(output_dir)
    if dataset_root is None:
        raise ValueError(f"Could not find PKLot/PKLot dataset directories under {output_dir}")
    print(f"dataset root: {dataset_root}")

    manifest_path = None
    if not args.no_manifest:
        manifest_path = build_manifest(dataset_root, args.manifest.expanduser(), args.max_files)

    if not args.no_layout:
        layout_xml = args.layout_xml.expanduser() if args.layout_xml is not None else None
        write_sample_layout(
            dataset_root,
            args.layout_output.expanduser(),
            args.dataset,
            layout_xml=layout_xml,
        )

    write_source_note(args.dataset, output_dir, manifest_path)


if __name__ == "__main__":
    main()
