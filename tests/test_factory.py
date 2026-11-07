import pytest
import torch

from src.models.factory import build_model, count_parameters

ENCODERS = {"unet": "resnet34", "deeplabv3plus": "resnet34", "segformer": "mit_b0"}


def _cfg(arch, inputs):
    return {
        "model": {"arch": arch, "encoder": ENCODERS[arch], "pretrained": None},  # None: no download in tests
        "data": {"inputs": inputs, "s2_bands": ["B2", "B3", "B4", "B8"]},
    }


@pytest.mark.parametrize("arch", list(ENCODERS))
@pytest.mark.parametrize("inputs, channels", [("s1", 2), ("s2", 4), ("s1s2", 6)])
def test_every_arch_builds_and_outputs_full_resolution_logits(arch, inputs, channels):
    model = build_model(_cfg(arch, inputs)).eval()
    with torch.no_grad():
        out = model(torch.randn(2, channels, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    assert count_parameters(model) > 0


def test_unknown_arch_rejected():
    with pytest.raises(ValueError):
        build_model({"model": {"arch": "fcn", "encoder": "resnet34"}, "data": {"inputs": "s1"}})
