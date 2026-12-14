"""Automated data leakage prevention tests for patient-level splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import load_config
from src.data.dataset import SliceRecord
from src.data.splitting import create_or_load_patient_splits, split_records_by_patient
from src.data.validation import DataLeakageError, assert_no_patient_leakage


def _make_synthetic_records(n_patients: int = 30, slices_per_patient: int = 4) -> list[SliceRecord]:
    recs = []
    for p in range(n_patients):
        cid = f"TCGA_SIM_{p:04d}"
        pid = f"{cid}_20010101"
        for s in range(slices_per_patient):
            recs.append(
                SliceRecord(
                    patient_id=pid,
                    case_id=cid,
                    slice_name=f"{pid}_{s + 1}",
                    slice_index=s + 1,
                    image_path=f"/tmp/{pid}_{s + 1}.tif",
                    mask_path=f"/tmp/{pid}_{s + 1}_mask.tif",
                    has_tumor=(s % 2 == 0 and p % 3 != 0),
                    tumor_pixels=120 if (s % 2 == 0 and p % 3 != 0) else 0,
                )
            )
    return recs


def test_patient_split_has_zero_leakage(tmp_path: Path) -> None:
    records = _make_synthetic_records(n_patients=30, slices_per_patient=4)
    split_file = tmp_path / "splits.json"
    payload = create_or_load_patient_splits(
        records=records,
        splits_file=split_file,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    assert_no_patient_leakage(payload)

    tr, va, te = split_records_by_patient(records, payload)
    tr_cases = {r.case_id for r in tr}
    va_cases = {r.case_id for r in va}
    te_cases = {r.case_id for r in te}

    assert len(tr_cases & va_cases) == 0
    assert len(tr_cases & te_cases) == 0
    assert len(va_cases & te_cases) == 0
    assert len(tr_cases) + len(va_cases) + len(te_cases) == 30


def test_leakage_detector_raises_on_overlapping_patient() -> None:
    bad_payload = {
        "splits": {
            "train": {"case_ids": ["P1", "P2"], "patient_ids": ["P1_a", "P2_a"]},
            "val": {"case_ids": ["P2", "P3"], "patient_ids": ["P2_a", "P3_a"]},
            "test": {"case_ids": ["P4"], "patient_ids": ["P4_a"]},
        }
    }
    with pytest.raises(DataLeakageError):
        assert_no_patient_leakage(bad_payload)


def test_saved_project_splits_have_no_leakage() -> None:
    cfg = load_config()
    splits_path = cfg.resolve_path(cfg.data.splits_file)
    if not splits_path.exists():
        pytest.skip("Project patient_splits.json not yet generated.")
    payload = json.loads(splits_path.read_text(encoding="utf-8"))
    assert_no_patient_leakage(payload)
