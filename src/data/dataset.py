"""Dataset discovery, integrity loading, and PyTorch Dataset/DataLoader builders."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import tifffile
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.augmentation import build_train_augmentations
from src.data.preprocessing import preprocess_pair
from src.utils.logging import get_logger
from src.utils.seed import worker_init_fn

logger = get_logger("neurofusion.data")

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class SliceRecord:
    """Metadata and file pointers for a single 2D MRI slice and its mask."""

    patient_id: str
    case_id: str
    slice_name: str
    slice_index: int
    image_path: str
    mask_path: str
    height: int = 256
    width: int = 256
    channels: int = 3
    has_tumor: bool = False
    tumor_pixels: int = 0


def _extract_case_id(patient_dir_name: str) -> str:
    """Normalize patient folder name (e.g. TCGA_CS_4941_19960909 -> TCGA_CS_4941)."""
    parts = patient_dir_name.split("_")
    if len(parts) >= 3 and parts[0].upper() == "TCGA":
        return "_".join(parts[:3])
    return patient_dir_name


def _extract_slice_index(stem: str) -> int:
    match = re.search(r"_(\d+)$", stem)
    return int(match.group(1)) if match else 0


def resolve_dataset_root(raw_dir: str | Path) -> Path:
    """Locate the canonical directory holding patient folders without mirror duplication."""
    base = Path(raw_dir)
    if not base.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {base}")

    # Mateusz Buda's archive frequently extracts both `kaggle_3m/` and a nested
    # `lgg-mri-segmentation/kaggle_3m/` mirror. Prefer top-level `kaggle_3m` first.
    direct_k3m = base / "kaggle_3m"
    if direct_k3m.is_dir():
        return direct_k3m

    # Check if base itself directly contains TCGA_* patient directories
    patient_dirs = [p for p in base.iterdir() if p.is_dir() and p.name.startswith("TCGA_")]
    if patient_dirs:
        return base

    # Search one level deeper for any directory containing patient subdirectories
    for sub in sorted(base.iterdir()):
        if sub.is_dir():
            sub_patients = [p for p in sub.iterdir() if p.is_dir() and p.name.startswith("TCGA_")]
            if sub_patients:
                return sub
            nested_k3m = sub / "kaggle_3m"
            if nested_k3m.is_dir():
                return nested_k3m

    return base


def _read_image_safe(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        return tifffile.imread(str(path))
    with Image.open(path) as img:
        return np.array(img)


def discover_dataset_records(
    raw_dir: str | Path,
    validate_files: bool = True,
) -> Tuple[List[SliceRecord], Dict[str, object]]:
    """Discover patient folders, match MRI slices to masks, and check integrity."""
    canonical_root = resolve_dataset_root(raw_dir)
    patient_dirs = sorted([p for p in canonical_root.iterdir() if p.is_dir()])

    records: List[SliceRecord] = []
    seen_keys: set[Tuple[str, str]] = set()
    corrupted_files: List[Dict[str, str]] = []
    unmatched_images: List[str] = []
    unmatched_masks: List[str] = []
    mask_unique_values: set[int] = set()
    dimensions_found: set[Tuple[int, ...]] = set()

    for p_dir in patient_dirs:
        patient_id = p_dir.name
        case_id = _extract_case_id(patient_id)
        files = sorted([f for f in p_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS])

        mask_lookup: Dict[str, Path] = {}
        image_files: List[Path] = []

        for f in files:
            if f.stem.endswith("_mask"):
                base_stem = f.stem[:-5]
                mask_lookup[base_stem] = f
            else:
                image_files.append(f)

        matched_stems: set[str] = set()
        for img_path in image_files:
            stem = img_path.stem
            mask_path = mask_lookup.get(stem)
            if mask_path is None:
                unmatched_images.append(str(img_path))
                continue
            matched_stems.add(stem)

            key = (patient_id, img_path.name)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            h, w, c = 256, 256, 3
            has_tumor = False
            tumor_pixels = 0

            if validate_files:
                try:
                    img_arr = _read_image_safe(img_path)
                    msk_arr = _read_image_safe(mask_path)
                    if img_arr.ndim < 2 or msk_arr.ndim < 2:
                        raise ValueError(f"Invalid dims img={img_arr.shape}, mask={msk_arr.shape}")
                    if img_arr.shape[:2] != msk_arr.shape[:2]:
                        raise ValueError(
                            f"Shape mismatch img={img_arr.shape[:2]} vs mask={msk_arr.shape[:2]}"
                        )
                    h, w = int(img_arr.shape[0]), int(img_arr.shape[1])
                    c = int(img_arr.shape[2]) if img_arr.ndim == 3 else 1
                    dimensions_found.add(tuple(int(d) for d in img_arr.shape))
                    uniq = np.unique(msk_arr)
                    mask_unique_values.update(int(v) for v in uniq.tolist())
                    tumor_pixels = int((msk_arr > 0).sum())
                    has_tumor = tumor_pixels > 0
                except Exception as exc:
                    corrupted_files.append(
                        {"image": str(img_path), "mask": str(mask_path), "error": str(exc)}
                    )
                    continue

            records.append(
                SliceRecord(
                    patient_id=patient_id,
                    case_id=case_id,
                    slice_name=img_path.stem,
                    slice_index=_extract_slice_index(img_path.stem),
                    image_path=str(img_path),
                    mask_path=str(mask_path),
                    height=h,
                    width=w,
                    channels=c,
                    has_tumor=has_tumor,
                    tumor_pixels=tumor_pixels,
                )
            )

        for stem, m_path in mask_lookup.items():
            if stem not in matched_stems:
                unmatched_masks.append(str(m_path))

    records.sort(key=lambda r: (r.patient_id, r.slice_index, r.slice_name))

    report: Dict[str, object] = {
        "canonical_root": str(canonical_root),
        "total_patient_dirs": len(patient_dirs),
        "unique_case_ids": len({r.case_id for r in records}),
        "valid_pairs": len(records),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "unmatched_images_count": len(unmatched_images),
        "unmatched_masks_count": len(unmatched_masks),
        "dimensions_found": [list(d) for d in sorted(dimensions_found)],
        "raw_mask_unique_values": sorted(mask_unique_values),
    }
    return records, report


class LGGSegmentationDataset(Dataset):
    """PyTorch Dataset for 2D brain MRI slices and binary tumor masks."""

    def __init__(
        self,
        records: List[SliceRecord],
        image_size: int = 256,
        transform: Optional[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.records = list(records)
        self.image_size = image_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        rec = self.records[index]
        raw_img = _read_image_safe(Path(rec.image_path))
        raw_mask = _read_image_safe(Path(rec.mask_path))

        img_norm, msk_bin = preprocess_pair(raw_img, raw_mask, image_size=self.image_size)
        if self.transform is not None:
            img_norm, msk_bin = self.transform(img_norm, msk_bin)

        img_tensor = torch.from_numpy(np.transpose(img_norm, (2, 0, 1)).copy()).float()
        msk_tensor = torch.from_numpy(msk_bin[None, ...].copy()).float()

        return {
            "image": img_tensor,
            "mask": msk_tensor,
            "patient_id": rec.patient_id,
            "case_id": rec.case_id,
            "slice_name": rec.slice_name,
            "has_tumor": bool(rec.has_tumor),
        }


def build_dataloaders(
    train_records: List[SliceRecord],
    val_records: List[SliceRecord],
    test_records: List[SliceRecord],
    image_size: int = 256,
    batch_size: int = 16,
    num_workers: int = 2,
    foreground_oversample_prob: float = 0.65,
    seed: int = 42,
    pin_memory: Optional[bool] = None,
) -> Dict[str, DataLoader]:
    """Create train, validation, and test DataLoaders with train-only augmentation."""
    train_tf = build_train_augmentations(image_size=image_size)

    train_ds = LGGSegmentationDataset(train_records, image_size=image_size, transform=train_tf)
    val_ds = LGGSegmentationDataset(val_records, image_size=image_size, transform=None)
    test_ds = LGGSegmentationDataset(test_records, image_size=image_size, transform=None)

    use_pin = torch.cuda.is_available() if pin_memory is None else pin_memory
    generator = torch.Generator().manual_seed(seed)

    # Foreground-aware weighted sampling on training slices to mitigate slice-level imbalance
    n_pos = sum(1 for r in train_records if r.has_tumor)
    n_neg = len(train_records) - n_pos
    sampler = None
    shuffle = True

    if 0 < foreground_oversample_prob < 1.0 and n_pos > 0 and n_neg > 0:
        w_pos = foreground_oversample_prob / n_pos
        w_neg = (1.0 - foreground_oversample_prob) / n_neg
        weights = torch.DoubleTensor([w_pos if r.has_tumor else w_neg for r in train_records])
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_records),
            replacement=True,
            generator=generator,
        )
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_pin,
        worker_init_fn=worker_init_fn,
        generator=generator if sampler is None else None,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    return {"train": train_loader, "val": val_loader, "test": test_loader}
