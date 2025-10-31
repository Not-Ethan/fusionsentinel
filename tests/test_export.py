"""Tests for TorchScript export of FusionSentinelModel."""

import pytest
import torch
import torch.nn as nn

from fusionsentinel.model import FusionSentinelModel


class _TracableWrapper(nn.Module):
    """Wraps FusionSentinelModel to return a tuple for TorchScript tracing."""

    def __init__(self, model: FusionSentinelModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        out = self.model(x)
        return out.seg_logits, out.anomaly_map


@pytest.fixture
def small_model_and_input():
    model = FusionSentinelModel(num_classes=4)
    model.eval()
    x = torch.randn(1, 6, 64, 64)
    return model, x


class TestTorchScriptExport:
    def test_torchscript_trace_succeeds(self, small_model_and_input):
        model, x = small_model_and_input
        wrapper = _TracableWrapper(model)
        wrapper.eval()
        traced = torch.jit.trace(wrapper, x)
        assert traced is not None

    def test_torchscript_output_matches_eager(self, small_model_and_input):
        model, x = small_model_and_input
        wrapper = _TracableWrapper(model)
        wrapper.eval()
        with torch.no_grad():
            eager_seg, eager_anomaly = wrapper(x)
        traced = torch.jit.trace(wrapper, x)
        with torch.no_grad():
            traced_seg, traced_anomaly = traced(x)
        assert torch.allclose(traced_seg, eager_seg, atol=1e-4)

    def test_torchscript_save_load(self, small_model_and_input, tmp_path):
        model, x = small_model_and_input
        wrapper = _TracableWrapper(model)
        wrapper.eval()
        traced = torch.jit.trace(wrapper, x)
        save_path = tmp_path / "model_traced.pt"
        torch.jit.save(traced, str(save_path))
        reloaded = torch.jit.load(str(save_path))
        with torch.no_grad():
            seg_orig, _ = traced(x)
            seg_reload, _ = reloaded(x)
        assert torch.allclose(seg_orig, seg_reload, atol=1e-4)

    def test_torchscript_anomaly_map_range(self, small_model_and_input, tmp_path):
        model, x = small_model_and_input
        wrapper = _TracableWrapper(model)
        wrapper.eval()
        traced = torch.jit.trace(wrapper, x)
        save_path = tmp_path / "model_traced.pt"
        torch.jit.save(traced, str(save_path))
        reloaded = torch.jit.load(str(save_path))
        with torch.no_grad():
            _, anomaly_map = reloaded(x)
        assert anomaly_map.min().item() >= 0.0
        assert anomaly_map.max().item() <= 1.0
