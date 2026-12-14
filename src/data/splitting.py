"""Patient-level dataset splitting (zero patient leakage across train/val/test)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from src.data.dataset import SliceRecord
from src.data.validation import assert_no_patient_leakage
from src.utils.logging import get_logger

logger = get_logger("neurofusion.splitting")


def create_or_load_patient_splits(
    records: List[SliceRecord],
    splits_file: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    force_recreate: bool = False,
) -> Dict[str, object]:
    """Create or load deterministic patient-level splits (70/15/15 by default)."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    path = Path(splits_file)
    if path.exists() and not force_recreate:
        with open(path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        assert_no_patient_leakage(existing)
        return existing

    # Group by canonical case_id to guarantee a patient never spans splits
    patient_stats: Dict[str, Dict[str, object]] = {}
    for rec in records:
        cid = rec.case_id
        if cid not in patient_stats:
            patient_stats[cid] = {
                "case_id": cid,
                "patient_dirs": set(),
                "n_slices": 0,
                "n_tumor_slices": 0,
            }
        patient_stats[cid]["patient_dirs"].add(rec.patient_id)  # type: ignore[union-attr]
        patient_stats[cid]["n_slices"] = int(patient_stats[cid]["n_slices"]) + 1
        if rec.has_tumor:
            patient_stats[cid]["n_tumor_slices"] = int(patient_stats[cid]["n_tumor_slices"]) + 1

    unique_cases = sorted(patient_stats.keys())
    if len(unique_cases) < 6:
        raise RuntimeError(
            f"Insufficient distinct patients ({len(unique_cases)}) to create a reliable "
            "patient-level train/val/test split without leakage."
        )

    # Sort deterministically by tumor slice ratio into 3 strata, then shuffle within strata
    # with seed=42 so train/val/test have balanced tumor prevalence.
    ranked = sorted(
        unique_cases,
        key=lambda c: (
            int(patient_stats[c]["n_tumor_slices"]) / max(1, int(patient_stats[c]["n_slices"])),
            c,
        ),
    )

    rng = random.Random(seed)
    n_total = len(ranked)
    n_train = round(n_total * train_ratio)
    n_val = round(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    # Stratified round-robin assignment after shuffling within 5 quantile buckets
    buckets: List[List[str]] = [[] for _ in range(5)]
    for idx, cid in enumerate(ranked):
        buckets[min(4, (idx * 5) // n_total)].append(cid)
    for b in buckets:
        rng.shuffle(b)

    ordered: List[str] = [cid for b in buckets for cid in b]
    # Interleave modulo 20 (14 train, 3 val, 3 test) to preserve strata balance
    train_cases: List[str] = []
    val_cases: List[str] = []
    test_cases: List[str] = []

    pool = list(ordered)
    rng.shuffle(pool)
    # Use stratified chunked sampling of size ~7
    train_cases, val_cases, test_cases = [], [], []
    # Re-order from strata buckets interleaved
    interleaved: List[str] = []
    max_len = max(len(b) for b in buckets)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                interleaved.append(b[i])

    # Assign proportionally along interleaved stratified sequence
    for idx, cid in enumerate(interleaved):
        slot = idx % 20
        if slot in (1, 8, 15) and len(val_cases) < n_val:
            val_cases.append(cid)
        elif slot in (4, 11, 18) and len(test_cases) < n_test:
            test_cases.append(cid)
        else:
            train_cases.append(cid)

    # Top up exact counts if rounding shifted slots
    while len(val_cases) < n_val and len(train_cases) > n_train:
        val_cases.append(train_cases.pop())
    while len(test_cases) < n_test and len(train_cases) > n_train:
        test_cases.append(train_cases.pop())

    train_cases.sort()
    val_cases.sort()
    test_cases.sort()

    def _collect_dirs(cids: List[str]) -> List[str]:
        dirs: List[str] = []
        for c in cids:
            dirs.extend(sorted(patient_stats[c]["patient_dirs"]))  # type: ignore[arg-type]
        return sorted(dirs)

    def _slice_counts(cids: List[str]) -> Dict[str, int]:
        slices = sum(int(patient_stats[c]["n_slices"]) for c in cids)
        tumor_slices = sum(int(patient_stats[c]["n_tumor_slices"]) for c in cids)
        return {
            "patients": len(cids),
            "slices": slices,
            "tumor_slices": tumor_slices,
            "empty_slices": slices - tumor_slices,
        }

    split_payload: Dict[str, object] = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "total_patients": n_total,
        "total_slices": len(records),
        "splits": {
            "train": {
                "case_ids": train_cases,
                "patient_ids": _collect_dirs(train_cases),
                "summary": _slice_counts(train_cases),
            },
            "val": {
                "case_ids": val_cases,
                "patient_ids": _collect_dirs(val_cases),
                "summary": _slice_counts(val_cases),
            },
            "test": {
                "case_ids": test_cases,
                "patient_ids": _collect_dirs(test_cases),
                "summary": _slice_counts(test_cases),
            },
        },
    }

    assert_no_patient_leakage(split_payload)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)
    logger.info(
        "Saved patient-level splits to %s (train=%d, val=%d, test=%d patients)",
        path,
        len(train_cases),
        len(val_cases),
        len(test_cases),
    )
    return split_payload


def split_records_by_patient(
    records: List[SliceRecord],
    split_payload: Dict[str, object],
) -> Tuple[List[SliceRecord], List[SliceRecord], List[SliceRecord]]:
    """Partition SliceRecord list strictly according to saved patient splits."""
    assert_no_patient_leakage(split_payload)
    splits = split_payload["splits"]  # type: ignore[index]
    train_set = set(splits["train"]["case_ids"])  # type: ignore[index]
    val_set = set(splits["val"]["case_ids"])  # type: ignore[index]
    test_set = set(splits["test"]["case_ids"])  # type: ignore[index]

    by_split: Dict[str, List[SliceRecord]] = defaultdict(list)
    for rec in records:
        if rec.case_id in train_set:
            by_split["train"].append(rec)
        elif rec.case_id in val_set:
            by_split["val"].append(rec)
        elif rec.case_id in test_set:
            by_split["test"].append(rec)

    return by_split["train"], by_split["val"], by_split["test"]
