"""Print what this machine can do for the project.

Run it on every machine before training (laptop, second device, Colab):
    python scripts/check_env.py
Exits with code 1 if a core package fails to import.
"""

import importlib
import platform
import shutil
import sys
from pathlib import Path

CORE_PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("segmentation_models_pytorch", "segmentation-models-pytorch"),
    ("transformers", "transformers"),
    ("rasterio", "rasterio"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("albumentations", "albumentations"),
    ("torchmetrics", "torchmetrics"),
    ("skimage", "scikit-image"),
    ("matplotlib", "matplotlib"),
    ("tensorboard", "tensorboard"),
    ("yaml", "pyyaml"),
    ("tqdm", "tqdm"),
]
OPTIONAL_PACKAGES = [("ee", "earthengine-api"), ("geemap", "geemap"), ("gradio", "gradio"), ("wandb", "wandb")]


def check(packages, required: bool) -> bool:
    ok = True
    for module, pip_name in packages:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "?")
            print(f"  ok       {pip_name:<30} {version}")
        except Exception as e:  # import errors can be ImportError or DLL/OSError on Windows
            if required:
                print(f"  MISSING  {pip_name:<30} ({type(e).__name__}: {e})")
                ok = False
            else:
                print(f"  -        {pip_name:<30} not installed")
    return ok


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    print(f"Python   {sys.version.split()[0]} ({platform.system()} {platform.release()}, {platform.machine()})")
    print(f"CPU      {platform.processor() or 'unknown'}")

    print("\nCore packages")
    core_ok = check(CORE_PACKAGES, required=True)
    print("\nOptional packages")
    check(OPTIONAL_PACKAGES, required=False)

    print("\nCompute")
    try:
        import torch

        from src.utils.device import amp_enabled, get_device

        device = get_device("auto")
        print(f"  device         {device}")
        print(f"  torch threads  {torch.get_num_threads()}")
        print(f"  CUDA           {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"  GPU            {props.name} ({props.total_memory / 1e9:.1f} GB)")
        print(f"  AMP            {'on' if amp_enabled(device) else 'off'}")
        x = torch.randn(256, 256, device=device)
        _ = (x @ x).sum().item()
        print("  tensor test    ok")
    except Exception as e:
        print(f"  compute check failed: {type(e).__name__}: {e}")
        core_ok = False

    usage = shutil.disk_usage(repo_root)
    print(f"\nDisk     {usage.free / 1e9:.1f} GB free on the project drive")

    print("\nResult:", "READY" if core_ok else "PROBLEMS FOUND (see above)")
    return 0 if core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
