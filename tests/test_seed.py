import random

import numpy as np
import torch

from src.utils.seed import set_seed


def _draw():
    return random.random(), np.random.rand(4), torch.rand(4)


def test_same_seed_gives_same_values():
    set_seed(123)
    a = _draw()
    set_seed(123)
    b = _draw()
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
    assert torch.equal(a[2], b[2])


def test_different_seeds_give_different_values():
    set_seed(1)
    a = torch.rand(8)
    set_seed(2)
    b = torch.rand(8)
    assert not torch.equal(a, b)
