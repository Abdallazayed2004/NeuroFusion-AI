"""Tests for all three segmentation architectures and NeuroFusion ablation variants."""

from __future__ import annotations

import pytest
import torch

from src.models.model_factory import build_model, get_model_summary


@pytest.mark.parametrize(
    "model_name",
    [
        "unet",
        "transunet",
        "neurofusion",
        "neurofusion_cnn_only",
        "neurofusion_no_multiscale",
    ],
)
def test_model_forward_pass_and_shapes(model_name: str) -> None:
    model = build_model(model_name)
    model.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, 256, 256), f"{model_name} output shape mismatch: {out.shape}"
    assert torch.isfinite(out).all(), f"{model_name} produced non-finite values"


def test_model_parameter_counts_and_intermediates() -> None:
    summaries = {}
    for name in ("unet", "transunet", "neurofusion"):
        m = build_model(name)
        s = get_model_summary(m, input_shape=(1, 3, 256, 256))
        assert s["total_params"] > 0
        assert s["trainable_params"] == s["total_params"]
        assert s["output_shape"] == [1, 1, 256, 256]
        summaries[name] = s

    # Verify NeuroFusion & TransUNet expose Transformer attention maps
    x = torch.randn(1, 3, 256, 256)
    for name in ("transunet", "neurofusion"):
        m = build_model(name)
        m.eval()
        with torch.no_grad():
            res = m.forward_with_intermediates(x, capture_attention=True)
        assert len(res["attention_maps"]) == 4
        attn = res["attention_maps"][0]
        assert attn.shape == (1, 8, 256, 256)
