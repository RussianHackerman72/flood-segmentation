import torch

VALID_DEVICES = ("auto", "cpu", "cuda", "mps")


def _mps_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def get_device(prefer: str = "auto") -> torch.device:
    """Pick the compute device.

    "auto" tries cuda, then mps, then falls back to cpu. An explicit choice that
    is not available raises instead of silently running somewhere else.
    """
    if prefer not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {prefer!r}")

    if prefer == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    if prefer == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available on this machine")
    if prefer == "mps" and not _mps_available():
        raise RuntimeError("device 'mps' requested but MPS is not available on this machine")
    return torch.device(prefer)


def configure_cpu_threads(n: int | None) -> None:
    """Limit PyTorch's intra-op CPU threads. None keeps the torch default."""
    if n is not None:
        if n < 1:
            raise ValueError(f"cpu_threads must be >= 1, got {n}")
        torch.set_num_threads(n)


def amp_enabled(device: torch.device, setting: str | bool = "auto") -> bool:
    """Mixed precision is only used on CUDA; "auto" turns it on there."""
    if device.type != "cuda":
        return False
    if setting == "auto":
        return True
    return bool(setting)
