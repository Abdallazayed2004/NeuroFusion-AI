"""Streamlit cached state, checkpoint loading, and experiment artifact loaders."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ProjectConfig, load_config
from src.data import discover_dataset_records, split_records_by_patient
from src.inference import (
    CheckpointNotAvailableError,
    SegmentationPredictor,
    discover_checkpoints,
    load_model_from_checkpoint,
)


@st.cache_resource
def get_project_config() -> ProjectConfig:
    return load_config()


@st.cache_resource
def get_cached_predictor(model_name: str) -> Tuple[Optional[SegmentationPredictor], Optional[str]]:
    """Load and cache a trained model checkpoint; never trains or fabricates weights."""
    cfg = get_project_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model, meta = load_model_from_checkpoint(model_name, cfg=cfg, device=device)
        eval_data = load_model_test_eval(model_name)
        threshold = float(eval_data.get("threshold", cfg.evaluation.default_threshold)) if eval_data else cfg.evaluation.default_threshold
        predictor = SegmentationPredictor(
            model=model,
            model_name=model_name,
            checkpoint_meta=meta,
            image_size=cfg.data.image_size,
            threshold=threshold,
            device=device,
        )
        return predictor, None
    except CheckpointNotAvailableError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Failed to load checkpoint for '{model_name}': {exc}"


def get_checkpoint_status() -> Dict[str, Optional[Path]]:
    return discover_checkpoints(get_project_config())


def has_remote_checkpoint(model_name: str) -> bool:
    cfg = get_project_config()
    return bool(cfg.hosting.hf_repo_id.strip() or cfg.hosting.checkpoint_urls.get(model_name, "").strip())


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_dataset_summary() -> Optional[Dict[str, Any]]:
    cfg = get_project_config()
    return _read_json(cfg.resolve_path(cfg.data.dataset_summary_file))


def load_patient_splits() -> Optional[Dict[str, Any]]:
    cfg = get_project_config()
    return _read_json(cfg.resolve_path(cfg.data.splits_file))


def load_comparison_results() -> Optional[Dict[str, Any]]:
    cfg = get_project_config()
    data = _read_json(cfg.resolve_path(cfg.artifacts.metrics_dir) / "model_comparison.json")
    if data and "table" in data and "records" not in data:
        data["records"] = data["table"]
    return data


def load_ablation_results() -> Optional[Dict[str, Any]]:
    cfg = get_project_config()
    data = _read_json(cfg.resolve_path(cfg.artifacts.metrics_dir) / "ablation_comparison.json")
    if data and "table" in data and "records" not in data:
        data["records"] = data["table"]
    return data


def load_model_history(model_name: str) -> Optional[Dict[str, Any]]:
    cfg = get_project_config()
    return _read_json(cfg.resolve_path(cfg.artifacts.metrics_dir) / f"{model_name}_history.json")


def load_model_test_eval(model_name: str) -> Optional[Dict[str, Any]]:
    cfg = get_project_config()
    return _read_json(cfg.resolve_path(cfg.artifacts.metrics_dir) / f"{model_name}_test_eval.json")


@st.cache_data
def get_held_out_test_samples(limit: int = 30) -> List[Dict[str, str]]:
    """Return a list of real tumor-positive slices from the held-out test split if dataset is local."""
    import tifffile

    cfg = get_project_config()
    raw_dir = cfg.resolve_path(cfg.data.raw_dir)
    splits_data = load_patient_splits()
    if not raw_dir.exists() or not splits_data:
        return []
    try:
        records, _ = discover_dataset_records(raw_dir, validate_files=False)
        _, _, test_recs = split_records_by_patient(records, splits_data)
        pos_recs = []
        # Step through test_recs in strides so multiple test patients appear early
        for r in test_recs:
            try:
                if tifffile.imread(r.mask_path).max() > 0:
                    pos_recs.append(r)
            except Exception:
                continue
        # Sample evenly across all tumor-positive test slices
        if pos_recs and len(pos_recs) > limit:
            step = len(pos_recs) / float(limit)
            chosen = [pos_recs[int(i * step)] for i in range(limit)]
        else:
            chosen = pos_recs if pos_recs else test_recs[:limit]
        return [
            {
                "label": f"{r.slice_name} ({r.case_id})",
                "image_path": r.image_path,
                "mask_path": r.mask_path,
                "patient_id": r.patient_id,
            }
            for r in chosen
        ]
    except Exception:
        return []
