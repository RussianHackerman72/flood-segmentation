# Flood Segmentation from Satellite Imagery

COMP6826 Deep Learning (BINUS) final project: pixel-level flood/water segmentation on Sen1Floods11 (Sentinel-1 SAR, Sentinel-2 optical, and fused inputs), comparing U-Net, DeepLabV3+ and SegFormer, with an Indonesian flood case study.

- Research plan: [ROADMAP.md](ROADMAP.md)
- Code plan, phase by phase: [CODE_ROADMAP.md](CODE_ROADMAP.md)

## Setup (Windows PowerShell)

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

On a machine with an NVIDIA GPU, install the matching CUDA build of torch from pytorch.org instead of the CPU line.

Check the machine and run the tests:

```bash
python scripts/check_env.py
pytest
```

`data/` and `outputs/` can be moved with the `FLOOD_DATA_ROOT` and `FLOOD_OUTPUT_ROOT` environment variables.

_Usage, results and figures will be added as later phases are completed._
