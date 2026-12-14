"""Inspect the downloaded LGG MRI Segmentation dataset and print integrity statistics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import discover_dataset_records, validate_dataset_integrity
from src.utils.logging import get_logger

logger = get_logger("neurofusion.inspect_dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect LGG MRI dataset files and pairs.")
    parser.add_argument("--data-dir", type=str, default=None, help="Override raw dataset directory.")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = cfg.resolve_path(args.data_dir or cfg.data.raw_dir)
    logger.info("Inspecting dataset at %s", raw_dir)

    records, report = discover_dataset_records(raw_dir, validate_files=True)
    integrity = validate_dataset_integrity(records, report)

    payload = {"integrity": integrity, "discovery": report}
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
