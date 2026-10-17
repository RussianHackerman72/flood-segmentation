import pytest
import torch

from src.utils.device import amp_enabled, get_device


def test_auto_returns_a_usable_device():
    device = get_device("auto")
    assert torch.zeros(2, device=device).sum().item() == 0


def test_cpu_always_available():
    assert get_device("cpu").type == "cpu"


def test_invalid_name_raises():
    with pytest.raises(ValueError):
        get_device("tpu")


def test_amp_off_on_cpu():
    assert amp_enabled(torch.device("cpu")) is False
    assert amp_enabled(torch.device("cpu"), True) is False
