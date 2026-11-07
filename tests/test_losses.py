import pytest
import torch

from src.losses import DiceBCELoss, MaskedBCEWithLogits, MaskedDiceLoss, build_loss


def _target():
    t = torch.tensor([[[1, 0], [-1, 1]]])  # [1, 2, 2], one NoData pixel
    return t


def test_ignored_pixels_get_no_gradient():
    target = _target()
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    DiceBCELoss()(logits, target).backward()
    assert logits.grad[0, 0, 1, 0] == 0  # the NoData pixel
    assert logits.grad[0, 0, 0, 0] != 0 and logits.grad[0, 0, 0, 1] != 0


def test_nodata_value_does_not_change_the_loss():
    target = _target()
    a = torch.tensor([[[[5.0, -5.0], [9.0, 5.0]]]])
    b = a.clone()
    b[0, 0, 1, 0] = -9.0  # change only the logit at the NoData pixel
    loss = DiceBCELoss()
    assert loss(a, target) == pytest.approx(loss(b, target).item())


def test_perfect_prediction_is_near_zero_and_wrong_is_large():
    target = _target()
    good = torch.tensor([[[[20.0, -20.0], [0.0, 20.0]]]])
    bad = -good
    loss = DiceBCELoss()
    assert loss(good, target).item() < 1e-3
    assert loss(bad, target).item() > 1.0


def test_all_nodata_batch_is_zero_bce():
    target = torch.full((1, 2, 2), -1)
    logits = torch.randn(1, 1, 2, 2, requires_grad=True)
    assert MaskedBCEWithLogits()(logits, target).item() == 0.0
    MaskedDiceLoss()(logits, target).backward()  # still differentiable, no NaN
    assert torch.isfinite(logits.grad).all()


def test_half_precision_logits_do_not_overflow():
    # Mimics CUDA mixed precision: 4 x 512 x 512 float16 logits, ~1M pixels
    logits = torch.full((4, 1, 512, 512), 5.0, dtype=torch.float16)
    target = torch.ones(4, 512, 512, dtype=torch.long)
    loss = DiceBCELoss()(logits, target)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        DiceBCELoss()(torch.zeros(1, 1, 3, 3), torch.zeros(1, 2, 2, dtype=torch.long))


def test_build_loss_reads_weights():
    loss = build_loss({"loss": {"bce_weight": 1.0, "dice_weight": 0.0, "ignore_index": -1}})
    target = _target()
    logits = torch.randn(1, 1, 2, 2)
    assert loss(logits, target).item() == pytest.approx(MaskedBCEWithLogits()(logits, target).item())
