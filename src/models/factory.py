"""Build a segmentation model from the config.

All three architectures come from segmentation-models-pytorch, so they share one
interface: any number of input channels (smp adapts the pretrained first layer)
and a single-channel logit map at full input resolution, [B, 1, H, W].
"""

import segmentation_models_pytorch as smp
import torch.nn as nn

from src.data.dataset import in_channels

ARCHITECTURES = {
    "unet": smp.Unet,
    "deeplabv3plus": smp.DeepLabV3Plus,
    "segformer": smp.Segformer,
}


def build_model(cfg: dict) -> nn.Module:
    model_cfg, data_cfg = cfg["model"], cfg["data"]
    arch = model_cfg["arch"]
    if arch not in ARCHITECTURES:
        raise ValueError(f"model.arch must be one of {list(ARCHITECTURES)}, got {arch!r}")
    return ARCHITECTURES[arch](
        encoder_name=model_cfg["encoder"],
        encoder_weights=model_cfg.get("pretrained"),  # "imagenet" or None
        in_channels=in_channels(data_cfg["inputs"], data_cfg.get("s2_bands") or []),
        classes=1,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
