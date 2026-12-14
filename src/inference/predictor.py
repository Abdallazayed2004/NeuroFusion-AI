"""End-to-end inference service with checkpoint loading, validation, and remote download support."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.config.config import ProjectConfig, load_config
from src.config.model_configs import get_model_config
from src.data.preprocessing import preprocess_image_array
from src.evaluation.metrics import compute_binary_segmentation_metrics
from src.inference.postprocessing import compute_mask_statistics, postprocess_probability_map
from src.models.model_factory import build_model
from src.utils.logging import get_logger
from src.utils.visualization import (
    create_probability_heatmap,
    create_tumor_overlay,
    normalize_for_display,
)

logger = get_logger("neurofusion.inference")

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class CheckpointNotAvailableError(FileNotFoundError):
    """Raised when a trained model checkpoint cannot be located locally or remotely."""


class InvalidMRIInputError(ValueError):
    """Raised when an uploaded image fails format, dimension, or decoding checks."""


def _try_download_checkpoint(
    model_name: str,
    dest_path: Path,
    cfg: ProjectConfig,
) -> Optional[Path]:
    """Attempt optional Hugging Face Hub or direct URL download if configured."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    hf_repo = cfg.hosting.hf_repo_id.strip()
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=hf_repo,
                filename=f"{model_name}_best.pt",
                local_dir=str(dest_path.parent),
            )
            return Path(downloaded)
        except Exception as exc:
            logger.warning("Hugging Face Hub download failed for %s: %s", model_name, exc)

    url = cfg.hosting.checkpoint_urls.get(model_name, "").strip()
    if url:
        try:
            tmp_dest = dest_path.with_suffix(".pt.part")
            try:
                import requests

                with requests.get(
                    url,
                    stream=True,
                    timeout=60,
                    headers={"User-Agent": "NeuroFusion-AI/1.0"},
                ) as resp:
                    resp.raise_for_status()
                    with open(tmp_dest, "wb") as out_f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                out_f.write(chunk)
            except ImportError:
                import urllib.request

                req = urllib.request.Request(url, headers={"User-Agent": "NeuroFusion-AI/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_dest, "wb") as out_f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)

            if tmp_dest.exists() and tmp_dest.stat().st_size > 0:
                tmp_dest.replace(dest_path)
                return dest_path
        except Exception as exc:
            logger.warning("URL checkpoint download failed for %s: %s", model_name, exc)

    return None


def discover_checkpoints(cfg: Optional[ProjectConfig] = None) -> Dict[str, Optional[Path]]:
    """Return paths to available best checkpoints for primary models."""
    cfg = cfg or load_config()
    ckpt_dir = cfg.resolve_path(cfg.artifacts.checkpoints_dir)
    found: Dict[str, Optional[Path]] = {}
    for model_name in ("unet", "transunet", "neurofusion"):
        candidate = ckpt_dir / f"{model_name}_best.pt"
        if candidate.exists() and candidate.stat().st_size > 0:
            found[model_name] = candidate
        else:
            found[model_name] = None
    return found


def load_model_from_checkpoint(
    model_name: str,
    checkpoint_path: Optional[str | Path] = None,
    cfg: Optional[ProjectConfig] = None,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a trained PyTorch segmentation model strictly from a saved checkpoint."""
    cfg = cfg or load_config()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = cfg.resolve_path(cfg.artifacts.checkpoints_dir)
    path = Path(checkpoint_path) if checkpoint_path else ckpt_dir / f"{model_name}_best.pt"

    if not path.exists():
        downloaded = _try_download_checkpoint(model_name, path, cfg)
        if downloaded is None or not downloaded.exists():
            raise CheckpointNotAvailableError(
                f"Trained checkpoint not found for '{model_name}' at '{path}'. "
                "Train the model via `python scripts/train.py` or configure "
                "NEUROFUSION_HF_REPO_ID / checkpoint URLs."
            )
        path = downloaded

    payload = torch.load(path, map_location=dev, weights_only=False)
    model_cfg_dict = dict(payload.get("model_config", {}))
    model_cfg_dict.pop("name", None)
    model_cfg = get_model_config(model_name, **model_cfg_dict)
    model = build_model(model_cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(dev)
    model.eval()
    return model, payload


def load_and_validate_mri_image(
    source: str | Path | Any,
    filename: Optional[str] = None,
    min_dim: int = 32,
    max_dim: int = 4096,
) -> np.ndarray:
    """Decode and validate an MRI image from a file path or file-like upload."""
    if filename is not None:
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise InvalidMRIInputError(
                f"Unsupported file format '{ext}'. Allowed: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
    elif isinstance(source, (str, Path)):
        ext = Path(source).suffix.lower()
        if ext and ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise InvalidMRIInputError(
                f"Unsupported file format '{ext}'. Allowed: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )

    try:
        with Image.open(source) as img:
            img.load()
            arr = np.array(img)
    except Exception as exc:
        raise InvalidMRIInputError(f"Could not decode image file: {exc}") from exc

    if arr.ndim not in (2, 3):
        raise InvalidMRIInputError(f"Expected 2D or 3D image array, got shape {arr.shape}.")

    h, w = arr.shape[:2]
    if h < min_dim or w < min_dim or h > max_dim or w > max_dim:
        raise InvalidMRIInputError(
            f"Image dimensions ({h}x{w}) out of supported range [{min_dim}, {max_dim}]."
        )

    # Convert grayscale or RGBA to 3-channel RGB so it matches model in_channels=3
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] == 4:
        arr = arr[..., :3]
    elif arr.shape[2] != 3:
        raise InvalidMRIInputError(f"Unsupported channel count {arr.shape[2]}; expected 1, 3, or 4.")

    return arr


class SegmentationPredictor:
    """High-level inference wrapper returning masks, probabilities, overlays, and timings."""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        checkpoint_meta: Optional[Dict[str, Any]] = None,
        image_size: int = 256,
        threshold: float = 0.5,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.checkpoint_meta = checkpoint_meta or {}
        self.image_size = image_size
        self.threshold = threshold
        self.device = device or next(model.parameters()).device
        self.model.eval()

    @torch.no_grad()
    def predict_array(
        self,
        image_rgb: np.ndarray,
        gt_mask: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        min_component_pixels: int = 0,
    ) -> Dict[str, Any]:
        thresh = self.threshold if threshold is None else float(threshold)
        tensor, resized_vis = preprocess_image_array(image_rgb, image_size=self.image_size)
        inp = tensor.unsqueeze(0).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = self.model(inp)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy()
        binary_mask = postprocess_probability_map(
            prob_map, threshold=thresh, min_component_pixels=min_component_pixels
        )

        gt_resized: Optional[np.ndarray] = None
        gt_metrics: Optional[Dict[str, float]] = None
        if gt_mask is not None:
            gt_pil = Image.fromarray((np.asarray(gt_mask) > 0).astype(np.uint8) * 255)
            gt_pil = gt_pil.resize((self.image_size, self.image_size), resample=Image.NEAREST)
            gt_resized = (np.array(gt_pil) > 0).astype(np.uint8)
            gt_metrics = compute_binary_segmentation_metrics(prob_map, gt_resized, threshold=thresh)

        vis_input = normalize_for_display(resized_vis)
        heatmap = create_probability_heatmap(prob_map)
        overlay = create_tumor_overlay(vis_input, binary_mask, gt_resized)
        stats = compute_mask_statistics(prob_map, binary_mask)

        return {
            "model_name": self.model_name,
            "threshold": thresh,
            "inference_time_ms": round(elapsed_ms, 2),
            "input_tensor": inp.detach().cpu(),
            "resized_input": vis_input,
            "prob_map": prob_map,
            "binary_mask": binary_mask,
            "probability_heatmap": heatmap,
            "overlay": overlay,
            "statistics": stats,
            "gt_mask": gt_resized,
            "gt_metrics": gt_metrics,
        }
