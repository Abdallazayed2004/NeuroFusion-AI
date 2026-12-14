"""Discover dataset, create/verify patient-level splits, and save dataset summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import (
    assert_no_patient_leakage,
    create_or_load_patient_splits,
    discover_dataset_records,
    generate_dataset_summary,
    validate_dataset_integrity,
)
from src.utils.logging import get_logger
from src.utils.seed import seed_everything

logger = get_logger("neurofusion.prepare_data")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare patient-level splits and dataset summary.")
    parser.add_argument("--data-dir", type=str, default=None, help="Override raw dataset directory.")
    parser.add_argument("--force", action="store_true", help="Recreate split file even if it exists.")
    args = parser.parse_args()

    cfg = load_config()
    seed_everything(cfg.seed)

    raw_dir = cfg.resolve_path(args.data_dir or cfg.data.raw_dir)
    splits_path = cfg.resolve_path(cfg.data.splits_file)
    summary_path = cfg.resolve_path(cfg.data.dataset_summary_file)

    records, report = discover_dataset_records(raw_dir, validate_files=True)
    validate_dataset_integrity(records, report)

    split_payload = create_or_load_patient_splits(
        records=records,
        splits_file=splits_path,
        train_ratio=cfg.data.split_ratios.train,
        val_ratio=cfg.data.split_ratios.val,
        test_ratio=cfg.data.split_ratios.test,
        seed=cfg.seed,
        force_recreate=args.force,
    )
    assert_no_patient_leakage(split_payload)

    summary = generate_dataset_summary(
        records=records,
        discovery_report=report,
        split_payload=split_payload,
        output_path=summary_path,
    )
    logger.info("Dataset summary written to %s", summary_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
