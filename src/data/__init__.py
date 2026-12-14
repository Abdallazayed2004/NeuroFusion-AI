"""Dataset discovery, preprocessing, augmentation, splitting, and leakage validation."""

from src.data.augmentation import build_train_augmentations
from src.data.dataset import (
    LGGSegmentationDataset,
    SliceRecord,
    build_dataloaders,
    discover_dataset_records,
    resolve_dataset_root,
)
from src.data.preprocessing import normalize_mri_slice, preprocess_image_array, preprocess_pair
from src.data.splitting import create_or_load_patient_splits, split_records_by_patient
from src.data.validation import (
    DataLeakageError,
    assert_no_patient_leakage,
    generate_dataset_summary,
    validate_dataset_integrity,
)

__all__ = [
    "DataLeakageError",
    "LGGSegmentationDataset",
    "SliceRecord",
    "assert_no_patient_leakage",
    "build_dataloaders",
    "build_train_augmentations",
    "create_or_load_patient_splits",
    "discover_dataset_records",
    "generate_dataset_summary",
    "normalize_mri_slice",
    "preprocess_image_array",
    "preprocess_pair",
    "resolve_dataset_root",
    "split_records_by_patient",
    "validate_dataset_integrity",
]
