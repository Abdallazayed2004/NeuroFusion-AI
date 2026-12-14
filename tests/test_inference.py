"""Tests for checkpoint saving/loading, inference pipeline, and invalid file handling."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import get_model_config, load_config
from src.inference.predictor import (
    CheckpointNotAvailableError,
    InvalidMRIInputError,
    SegmentationPredictor,
    load_and_validate_mri_image,
    load_model_from_checkpoint,
)
from src.models import build_model


def test_checkpoint_roundtrip_and_predictor(tmp_path: Path) -> None:
    cfg = load_config()
    m_cfg = get_model_config("neurofusion", in_channels=3, image_size=256)
    model = build_model(m_cfg)

    ckpt_path = tmp_path / "neurofusion_best.pt"
    from dataclasses import asdict
    torch.save(
        {
            "epoch": 1,
            "model_name": "neurofusion",
            "model_config": asdict(m_cfg),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    loaded, meta = load_model_from_checkpoint(
        "neurofusion",
        checkpoint_path=ckpt_path,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert meta["epoch"] == 1

    predictor = SegmentationPredictor(loaded, model_name="neurofusion", checkpoint_meta=meta)
    dummy_mri = np.random.randint(0, 255, size=(256, 256, 3), dtype=np.uint8)
    result = predictor.predict_array(dummy_mri)

    assert result["prob_map"].shape == (256, 256)
    assert result["binary_mask"].shape == (256, 256)
    assert result["overlay"].shape == (256, 256, 3)
    assert result["gt_metrics"] is None
    assert result["inference_time_ms"] >= 0.0


def test_missing_checkpoint_raises_explicit_error(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.hosting.hf_repo_id = ""
    cfg.hosting.checkpoint_urls = {}
    with pytest.raises(CheckpointNotAvailableError):
        load_model_from_checkpoint(
            "unet",
            checkpoint_path=tmp_path / "does_not_exist.pt",
            cfg=cfg,
            device=torch.device("cpu"),
        )


def test_invalid_mri_file_handling() -> None:
    bad_bytes = io.BytesIO(b"not-an-image-payload")
    with pytest.raises(InvalidMRIInputError):
        load_and_validate_mri_image(bad_bytes, filename="corrupted.png")

    valid_img = Image.fromarray(np.zeros((64, 64), dtype=np.uint8))
    buf = io.BytesIO()
    valid_img.save(buf, format="PNG")
    buf.seek(0)
    with pytest.raises(InvalidMRIInputError):
        load_and_validate_mri_image(buf, filename="bad_ext.pdf")

    tiny_img = Image.fromarray(np.zeros((8, 8), dtype=np.uint8))
    tiny_buf = io.BytesIO()
    tiny_img.save(tiny_buf, format="PNG")
    tiny_buf.seek(0)
    with pytest.raises(InvalidMRIInputError):
        load_and_validate_mri_image(tiny_buf, filename="tiny.png")
