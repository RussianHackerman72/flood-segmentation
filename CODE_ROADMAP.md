# Flood Segmentation — Code Roadmap

**Companion to [ROADMAP.md](ROADMAP.md).** `ROADMAP.md` covers *what* we're researching and *why* (RQ1–RQ3, experiment matrix, expected results). This file covers the **code**: what we'll build, the software it needs, and, phase by phase, which files, classes and functions to write.

Phase numbers (0–8) and research questions (RQ1–RQ3) match `ROADMAP.md`.

---

## 1. What we're building

### System overview

```
                       ┌──────────────────────────── TRAINING SIDE ────────────────────────────┐
 Sen1Floods11 bucket   │                                                                       │
 (HTTPS, public)       │  scripts/fetch_subset.py ──► data/<tier>/{S1Hand,S2Hand,LabelHand,     │
        │              │                                          splits/}                     │
        └──────────────┼──►      │                                                            │
                       │         ▼                                                            │
                       │  src/data/stats.py ──► data/processed/norm_stats_<tier>.json         │
                       │         │               (train split only)                           │
                       │         ▼                                                            │
                       │  src/data/dataset.py  (inputs: s1 | s2 | s1s2, NoData kept as -1)    │
                       │         │                                                            │
                       │         ▼                                                            │
                       │  src/models/factory.py ──► U-Net / DeepLabV3+ / SegFormer            │
                       │         │                                                            │
                       │         ▼                                                            │
                       │  src/train.py (+ engine, losses, checkpoint, logging)                │
                       │         │                                                            │
                       │         ▼                                                            │
                       │  outputs/<exp>_s<seed>/{best.pt,last.pt,config.yaml,tb/}             │
                       │         │                                                            │
                       │         ▼                                                            │
                       │  src/evaluate.py ──► outputs/results.csv, per_chip.csv ──► figures   │
                       └─────────┼─────────────────────────────────────────────────────────────┘
                                 │ best checkpoint
                       ┌─────────▼──────────────────── APPLICATION SIDE ──────────────────────┐
 Google Earth Engine   │                                                                      │
 COPERNICUS/S1_GRD ───►│  src/gee/export_indonesia.py ──► data/indonesia/*.tif (before/during)│
                       │         │                                                            │
                       │         ▼                                                            │
                       │  src/predict.py  (tile 512 + overlap → model → stitch → GeoTIFF)     │
                       │         │                                                            │
                       │         ▼                                                            │
                       │  flood maps + flooded km²  ──►  report figures / optional Gradio demo│
                       └──────────────────────────────────────────────────────────────────────┘
```

### What exists at the end

| Artifact | Where |
|----------|-------|
| Installable Python package with data, model, training, eval and prediction code | `src/` |
| Config-driven experiments (one YAML per run) | `configs/` |
| CLI entry points | `python -m src.train`, `src.evaluate`, `src.predict`, `src.gee.export_indonesia` |
| Data fetch + helper scripts | `scripts/` |
| EDA, baseline, and figure notebooks | `notebooks/` |
| Unit + smoke tests | `tests/` |
| Results table, per-chip metrics | `outputs/results.csv`, `outputs/<run>/per_chip.csv` |
| Checkpoints (best + last per run) | `outputs/<run>/` (backed up off-machine) |
| Report-quality figures | `outputs/figures/` |
| Georeferenced Indonesia flood masks + area estimate | `outputs/indonesia/` |
| Optional demo app | `app/demo.py` |

---

## 2. Software needed

### 2.1 Already on the laptop
- **Python 3.11.9** (meets the 3.10+ requirement)
- **Git 2.54**

### 2.2 To install

| Tool | Why | When |
|------|-----|------|
| VS Code (+ Python & Jupyter extensions) | Editing, notebooks, debugging | Phase 0 |
| Project virtual env (`.venv`) | Isolated dependencies | Phase 0 |
| PyTorch **CPU build** | The laptop has no NVIDIA GPU | Phase 0 |
| Core Python packages (`requirements.txt`) | See below | Phase 0 |
| TensorBoard | Training curves (comes with `requirements.txt`) | Phase 4 |
| QGIS (free) | Look at GeoTIFFs; optionally hand-label Indonesian chips | Phase 1 (viewing), Phase 7 (labels) |
| Google Earth Engine account (noncommercial) | Indonesian Sentinel-1 imagery | **Register in Phase 0**, use in Phase 7 |
| Google Cloud CLI (`gsutil`) | *Optional* — only to browse the bucket; `fetch_subset.py` doesn't need it | If paths change |

**Setup commands (PowerShell, from the project root):**

```bash
python -m venv .venv
```

```bash
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install --upgrade pip
```

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

On a CUDA machine (second device or Colab), swap the torch line for the matching CUDA wheel from pytorch.org. Everything else stays the same.

**`requirements.txt` (core; `torch`/`torchvision` are left out because they're installed by the line above):** `segmentation-models-pytorch`, `transformers`, `rasterio`, `numpy`, `pandas`, `albumentations`, `torchmetrics`, `scikit-image`, `matplotlib`, `tensorboard`, `pyyaml`, `tqdm`, `pytest`.
**`requirements-optional.txt`:** `earthengine-api`, `geemap` (Phase 7), `gradio` (Phase 8), `wandb` (if preferred over TensorBoard).

Pin exact versions once Phase 0 installs cleanly (`pip freeze` → copy the relevant lines).

### 2.3 Hardware reality and compute ladder

The laptop was checked: **Intel i5-10310U (4 cores / 8 threads), 15.7 GB RAM, Intel UHD Graphics (no CUDA), ~16.6 GB free on C:**.

| Tier | Machine | Use it for |
|------|---------|-----------|
| 1 | **Laptop** (CPU only) | All coding, tests, EDA, baselines, dev-tier runs, U-Net/DeepLabV3+ on the working tier with 256×256 crops |
| 2 | **Second device** | Longer runs and multi-seed grids. Run `scripts/check_env.py` on it first to see whether it has a CUDA GPU |
| 3 | **Google Colab / Kaggle** (free T4 GPU) | Only if tiers 1–2 are too slow: SegFormer, the full HandLabeled set, RQ3 |

The Phase 4 benchmark (`scripts/benchmark_epoch.py`) decides when to move up a tier.

**Code rules that follow from this:**
- Pick the device automatically: `cuda` → `mps` → `cpu`. Nothing is hard-coded to CUDA.
- Use mixed precision (AMP) **only** when CUDA is available.
- Set `torch.set_num_threads(...)` from the config, and use `num_workers` 2–4.
- On CPU, train on 256×256 random crops; always evaluate on full 512×512 chips.
- Every CLI accepts `--subset N` so a full pipeline run on a few chips takes minutes.
- Don't bother with Intel iGPU acceleration (DirectML / IPEX). It's possible, but the setup risk isn't worth it here.

### 2.4 Dataset scope: subsets of Sen1Floods11, not the full dataset

All data comes from **`fetch_dev_subset.py`** (moved to `scripts/fetch_subset.py` in Phase 1). It:
- uses only the standard library and HTTPS from `https://storage.googleapis.com/sen1floods11/v1.1`
- reads the official HandLabeled split CSVs and **randomly samples N chips per split** (default 16 train / 4 valid / 4 test, seed 42)
- downloads `S1Hand`, `LabelHand`, and `S2Hand` (skip S2 with `--no-s2`)
- writes subset split CSVs with rows `<chip>_S1Hand.tif,<chip>_LabelHand.tif`

**Output layout (this is the contract `src/data/io.py` reads):**

```
data/<tier>/
├── S1Hand/<chip>_S1Hand.tif        # 2 bands: VV, VH (dB)
├── S2Hand/<chip>_S2Hand.tif        # 13 bands: B1..B12 incl. B8A
├── LabelHand/<chip>_LabelHand.tif  # -1 NoData, 0 dry, 1 water
└── splits/flood_{train,valid,test}_data.csv
```

**Data tiers**

| Tier | Folder | Size (train/valid/test) | Used in |
|------|--------|-------------------------|---------|
| dev | `data/dev` | 16 / 4 / 4 (script defaults) | Phases 1–4, tests, overfit check |
| working | `data/work` | ~100 / 30 / 30 (adjust to disk and speed) | Phase 5–6 experiments |
| full HandLabeled | `data/full` | all chips in the official splits | Only if time and compute allow (tier 2–3 machine) |

**Gaps in the current script, and how the roadmap handles them:**

| Gap | Effect | Fix (Phase 1 task) |
|-----|--------|--------------------|
| One RNG is shared across all splits | Changing `--train` also changes which valid/test chips you get | Separate RNG per split, plus `--test-from <csv>` to reuse a fixed test list |
| No `S1OtsuLabelHand` | Can't score the dataset's own Otsu masks | Compute Otsu ourselves (`skimage`), and add `--layers` to optionally fetch it |
| No `JRCWaterHand` | No permanent-water layer for "flood-only" scoring | `--layers JRCWaterHand` when Phase 6 needs it |
| No WeaklyLabeled data | RQ3 can't run | Stretch goal: a `--weak` mode for a small weak-label sample |
| No Bolivia held-out split | No unseen-region test | Report per-country metrics instead (country = filename prefix) |
| No record of what was fetched | Tiers are hard to reproduce | Write `manifest.json` (args, chip IDs, MB) |

**The test set is fixed:** once chosen, the same test chips are used for every experiment and every tier from then on. A 4-chip test set is only for checking the code, never for reported results.

---

## 3. Config schema

Set this up in Phase 0 so every later module reads the same keys. Experiment YAMLs override only what they change.

```yaml
# configs/base.yaml
seed: 42
device: auto              # auto | cpu | cuda | mps
cpu_threads: null         # null = torch default

data:
  root: data/dev          # data/dev | data/work | data/full
  inputs: s1              # s1 | s2 | s1s2
  s2_bands: [B2, B3, B4, B8]
  stats: data/processed/norm_stats_dev.json
  sar_clip: [-30.0, 5.0]
  crop_size: 256          # null = full 512x512
  subset: null            # int = use first N chips per split

loader:
  batch_size: 4
  num_workers: 2

model:
  arch: unet              # unet | deeplabv3plus | segformer
  encoder: resnet34       # segformer: mit_b0 / mit_b1
  pretrained: imagenet

loss:
  bce_weight: 0.5
  dice_weight: 0.5
  ignore_index: -1

train:
  epochs: 40
  lr: 3.0e-4
  weight_decay: 1.0e-4
  optimizer: adamw
  scheduler: cosine       # cosine | plateau
  early_stopping_patience: 8
  amp: auto               # on only if CUDA

logging:
  backend: tensorboard    # tensorboard | wandb
  out_root: outputs
  log_images_every: 5
```

```yaml
# configs/experiments/e1_unet_s1.yaml
name: e1_unet_s1
data:
  root: data/work
  inputs: s1
  stats: data/processed/norm_stats_work.json
model:
  arch: unet
```

---

## 4. Code phase roadmap

Each phase lists the device, the software touched, **every file and function to write**, the tests, the outputs, and "Done when". Signatures are a guide; adjust them if something fits better while coding.

---

### Phase 0 — Setup · Week 1 · Laptop

**Software:** Python venv, CPU PyTorch, Git, VS Code. Also submit the GEE registration now.

**Build**

| File | Contents |
|------|----------|
| `.gitignore` | `data/`, `outputs/`, `*.pt`, `.venv/`, `.env`, `__pycache__/`, `.ipynb_checkpoints/` |
| `requirements.txt`, `requirements-optional.txt` | As in §2.2 |
| `pyproject.toml` | Makes `src` installable (`pip install -e .`) so imports work in notebooks and scripts |
| `src/utils/seed.py` | `set_seed(seed: int) -> None`: seeds `random`, NumPy, torch (+ CUDA if present) and sets `cudnn.deterministic` |
| `src/utils/device.py` | `get_device(prefer: str = "auto") -> torch.device`, `configure_cpu_threads(n: int \| None) -> None`, `amp_enabled(device) -> bool` |
| `src/utils/config.py` | `load_config(path) -> dict` (deep-merges onto `configs/base.yaml`), `deep_merge(a, b) -> dict`, `save_config(cfg, out_dir) -> None` (freezes a copy into each run folder) |
| `src/utils/paths.py` | `DATA_ROOT`, `OUTPUT_ROOT`, overridable by env vars `FLOOD_DATA_ROOT` / `FLOOD_OUTPUT_ROOT` (so the second device and Colab can point elsewhere) |
| `scripts/check_env.py` | Prints Python/torch/smp/rasterio versions, the chosen device, the CUDA GPU name if any, and free disk |
| `configs/base.yaml` | Schema from §3 |
| `notebooks/00_colab_bootstrap.ipynb` | Only if you move to Colab: clone, install, mount Drive, set env vars |

**Tests:** `tests/test_seed.py` (same seed → identical random tensors), `tests/test_config.py` (override merges correctly; untouched keys survive).

**Done when**
- [ ] `pip install -r requirements.txt` and `pip install -e .` succeed in `.venv`
- [ ] `python scripts/check_env.py` runs and reports `cpu` on the laptop
- [ ] `pytest` passes
- [ ] GEE registration submitted
- [ ] First commit pushed to GitHub

---

### Phase 1 — Data acquisition + EDA · Weeks 1–2 · Laptop

**Software:** the fetch script, rasterio, matplotlib, Jupyter, QGIS (optional, for viewing).

**Build**

| File | Contents |
|------|----------|
| `scripts/fetch_subset.py` | The existing `fetch_dev_subset.py`, moved here. Keep the stdlib-only, HTTPS approach and the output layout. **Upgrades:** separate RNG per split (`random.Random(f"{seed}-{split}")`); `--test-from <csv>` to reuse a fixed test list; `--train/--valid/--test all`; `--layers` to add `JRCWaterHand` / `S1OtsuLabelHand`; write `manifest.json` (args, chip IDs, total MB) |
| `src/data/io.py` | `ChipRecord` dataclass (`chip_id`, `country`, `s1`, `s2`, `label`, `jrc=None`, `otsu=None`, `has_s2`)<br>`read_tif(path) -> tuple[np.ndarray, dict]` (array as float32 `[C,H,W]` + rasterio profile)<br>`chip_id_from_filename(name: str) -> str` (same `split("_S1Hand")` rule the script uses)<br>`country_from_chip_id(cid) -> str` (prefix before the first `_`, e.g. `Ghana`)<br>`load_split(data_root, split) -> list[ChipRecord]` (parses `splits/flood_<split>_data.csv` exactly as the script writes it; checks the files exist) |
| `src/data/stats.py` | `compute_channel_stats(records, modality, bands, clip) -> dict` (**train split only**; streaming mean/std plus 1st/99th percentiles; ignores NaN/inf)<br>`save_stats(stats, path)`, `load_stats(path) -> dict`<br>CLI: `python -m src.data.stats --root data/dev --out data/processed/norm_stats_dev.json` |
| `src/viz/plots.py` (v1) | `sar_to_display(db, clip) -> np.ndarray`, `s2_rgb(s2, bands=("B4","B3","B2")) -> np.ndarray`, `label_to_rgb(mask)`, `show_chip(rec, ax=None)` (VV, VH, S2 RGB, label side by side) |
| `notebooks/01_eda.ipynb` | Calls the functions above: band counts and value ranges, NaN/inf/NoData rates, label distribution, **water % per chip and overall**, split sizes, a 10-chip grid |

**Tests:** `tests/conftest.py` creates tiny synthetic GeoTIFFs and a split CSV in a temp folder that mimic the script's layout. `tests/test_io.py` checks `load_split`, ID parsing, the country parsing, and the missing-file errors.

**Done when**
- [ ] `python scripts/fetch_subset.py` produces `data/dev` (16/4/4), and `manifest.json` records its size
- [ ] EDA notebook shows the visualizations and class-imbalance numbers
- [ ] `norm_stats_dev.json` is computed from the dev **train** split only
- [ ] Decided the working-tier sizes based on the measured MB per chip

---

### Phase 2 — Data pipeline · Weeks 2–3 · Laptop

**Software:** PyTorch `Dataset`/`DataLoader`, albumentations.

**Build**

| File | Contents |
|------|----------|
| `src/data/preprocess.py` | `S2_BANDS = ["B1","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B10","B11","B12"]` (order in `S2Hand`)<br>`select_s2_bands(x, bands) -> np.ndarray`<br>`clean_sar(x, fill=-30.0, clip=(-30, 5))` (NaN/inf → fill, then clip)<br>`clean_optical(x, fill=0.0, clip=None)`<br>`normalize(x, mean, std) -> np.ndarray` (per channel) |
| `src/data/transforms.py` | `build_train_transforms(cfg) -> A.Compose` (HorizontalFlip, VerticalFlip, RandomRotate90, optional RandomCrop to `crop_size`; **no color jitter**)<br>`build_eval_transforms(cfg) -> A.Compose` (no-op or center pad)<br>The mask is passed as `mask=` so it gets the same spatial transforms as the image |
| `src/data/dataset.py` | `in_channels(inputs, s2_bands) -> int` (s1 = 2, s2 = len(bands), s1s2 = 2 + len(bands))<br>`class Sen1Floods11Dataset(Dataset)`: `__init__(root, split, inputs, s2_bands, stats, transform=None, subset=None)`; `__getitem__ -> {"image": FloatTensor[C,H,W], "mask": LongTensor[H,W] ∈ {-1,0,1}, "chip_id": str}`. Early fusion = channel concatenation. Gives a clear error if an s2 mode is used on a `--no-s2` tier |
| `src/data/loaders.py` | `build_datasets(cfg) -> dict[str, Dataset]`, `build_dataloaders(cfg, device) -> tuple[DataLoader, DataLoader, DataLoader]` (`pin_memory` only on CUDA; `drop_last` on train) |

**Tests:** `tests/test_dataset.py`: shapes for each of `s1`/`s2`/`s1s2`, float32 image, no NaN after preprocessing, mask values ⊆ {-1, 0, 1}, `subset` limits the length. `tests/test_transforms.py`: put a marker pixel in both image and mask, augment, and check they still line up.

**Done when**
- [ ] One batch loads for each input mode with the right shapes (2, 4, 6 channels)
- [ ] `pytest` passes
- [ ] An augmentation sanity-check cell in `01_eda.ipynb` shows image and mask still aligned

---

### Phase 3 — Metrics + baselines · Week 3 · Laptop

**Software:** NumPy/torch, scikit-image, pandas.

**Build**

| File | Contents |
|------|----------|
| `src/metrics.py` | `confusion_counts(pred, target, ignore_index=-1) -> tuple[int,int,int,int]` (TP, FP, FN, TN on valid pixels only)<br>`iou(tp, fp, fn)`, `f1(tp, fp, fn)`, `precision(tp, fp)`, `recall(tp, fn)`, `accuracy(tp, fp, fn, tn)` (safe for empty classes)<br>`class SegMetrics`: `update(logits_or_pred, target, threshold=0.5)`, `compute() -> dict`, `reset()`. Counts are summed over the **whole dataset**, never averaged per batch |
| `src/baselines.py` | `otsu_from_vh(vh_db, valid_mask) -> np.ndarray` (**primary Otsu baseline**: `skimage.filters.threshold_otsu` on valid VH pixels; water = below threshold)<br>`score_otsu(records) -> dict`, `score_all_dry(records) -> dict` (all-zeros prediction)<br>`score_provided_otsu(records) -> dict` (only if `S1OtsuLabelHand` was fetched via `--layers`)<br>CLI: `python -m src.baselines --root data/dev --split test` |
| `src/results.py` | `RESULT_COLUMNS = [exp, model, inputs, labels, seed, tier, split, iou, f1, precision, recall, acc, n_chips]`<br>`append_result(row: dict, path="outputs/results.csv")` (creates the header on first write) |
| `notebooks/02_baseline_otsu.ipynb` | Visual Otsu vs. label comparison; shows why accuracy is misleading |

**Tests:** `tests/test_metrics.py`: hand-computed 3×3 examples; all-ignored pixels; no water in target; perfect prediction gives IoU 1.0; `SegMetrics` over 2 batches equals one combined batch. `tests/test_baselines.py`: Otsu on a synthetic bimodal image separates the two modes.

**Done when**
- [ ] Metric tests pass with hand-computed values
- [ ] Otsu and all-dry scores are written to `outputs/results.csv` (dev tier; re-run later on the working tier)

---

### Phase 4 — Training framework + first U-Net · Weeks 4–5 · Laptop → benchmark decides

**Software:** segmentation-models-pytorch, transformers, TensorBoard.

**Build**

| File | Contents |
|------|----------|
| `src/models/factory.py` | `build_model(cfg) -> nn.Module` dispatches on `cfg.model.arch`:<br>• `unet` / `deeplabv3plus` → `smp.Unet` / `smp.DeepLabV3Plus(encoder_name, encoder_weights, in_channels, classes=1)`<br>• `segformer` → `SegFormerWrapper`<br>`adapt_first_conv(conv: nn.Conv2d, in_channels) -> nn.Conv2d` (repeat/average the pretrained RGB weights for 2, 4 or 6 channels)<br>Every model returns logits of shape `[B,1,H,W]` |
| `src/models/segformer_wrapper.py` | `class SegFormerWrapper(nn.Module)`: loads `SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", num_labels=1)`, adapts the patch-embedding conv to `in_channels`, and bilinearly upsamples the 1/4-resolution logits to input size |
| `src/losses.py` | `MaskedBCEWithLogits(ignore_index=-1)`, `MaskedDiceLoss(ignore_index=-1, smooth=1.0)`, `DiceBCELoss(bce_weight, dice_weight, ignore_index)`, `build_loss(cfg) -> nn.Module` |
| `src/engine.py` | `train_one_epoch(model, dl, loss_fn, opt, scaler, device, amp) -> dict` (loss + metrics)<br>`validate(model, dl, loss_fn, device) -> dict`<br>`class EarlyStopping(patience, mode="max")` with `step(value) -> bool` |
| `src/checkpoint.py` | `save_checkpoint(path, model, opt, sched, scaler, epoch, best_metric, cfg)`<br>`load_checkpoint(path, model, opt=None, sched=None, scaler=None) -> dict`<br>`best.pt` (by **val water IoU**) and `last.pt` (every epoch, for resuming) |
| `src/logging_utils.py` | `class RunLogger`: `log_scalars(dict, step)`, `log_prediction_grid(images, masks, preds, step)`, `close()`; TensorBoard backend with optional W&B |
| `src/optim.py` | `build_optimizer(cfg, params)` (AdamW), `build_scheduler(cfg, opt)` (cosine / ReduceLROnPlateau) |
| `src/train.py` | CLI: `python -m src.train --config configs/experiments/e1_unet_s1.yaml [--seed 0] [--resume] [--subset 8] [--overfit-batch] [--max-epochs N] [--init-from ckpt]`<br>`main()`: load config → seed → device → loaders → model → loss/opt/sched → loop with early stopping → write `done.flag`. Output folder: `outputs/<name>_s<seed>/` |
| `scripts/benchmark_epoch.py` | Times N train steps + a validation pass for a given config and device, and projects minutes per epoch and per experiment. **Run it on the laptop, then on the second device**: the decision point for moving up a compute tier |

**Tests:**
- `tests/test_losses.py`: ignored pixels contribute zero gradient; a perfect prediction gives ≈ 0 loss.
- `tests/test_factory.py`: each arch builds with 2, 4 and 6 input channels and returns `[B,1,H,W]` (with `pretrained=None` so tests run offline).
- `tests/test_train_smoke.py`: 2 steps on 4 synthetic chips on CPU, then a save → resume round trip restores the epoch and optimizer state.

**Done when**
- [ ] `--overfit-batch` drives one batch to near-perfect IoU
- [ ] A full dev-tier run completes; then a working-tier U-Net S1 run beats Otsu on validation
- [ ] Killing a run and restarting with `--resume` continues from `last.pt`
- [ ] `benchmark_epoch.py` numbers recorded, and the compute tier for Phase 5 chosen

---

### Phase 5 — Experiments · Weeks 6–7 · Laptop / second device (Colab for SegFormer or RQ3 if needed)

**Software:** everything above; Colab/Kaggle only if the benchmark says so.

**Build**

| File | Contents |
|------|----------|
| Working tier data | `python scripts/fetch_subset.py --out data/work --train 100 --valid 30 --test 30` (sizes from Phase 1). Lock the test list, then recompute `norm_stats_work.json` on `data/work` train |
| `configs/experiments/` | `e1_unet_s1.yaml`, `e2_unet_s2.yaml`, `e3_unet_s1s2.yaml`, `e4_deeplab_<best>.yaml`, `e5_segformer_<best>.yaml`, (stretch) `e6_weak_to_hand.yaml` |
| `scripts/run_grid.py` | `python scripts/run_grid.py --configs configs/experiments/e*.yaml --seeds 0 1 2`: runs each config × seed, **skips runs that have `done.flag`**, then calls evaluate and appends to `results.csv`. Safe to stop and restart |
| `src/results.py` (add) | `aggregate(path) -> pd.DataFrame` (mean ± std of each metric across seeds, grouped by exp) |
| RQ3 (stretch) | `fetch_subset.py --weak N` (small WeaklyLabeled sample: `S1Weak` + `S1OtsuLabelWeak`; confirm the bucket path first); a `labels: hand \| weak` option in `Sen1Floods11Dataset`; pretrain on weak, then `--init-from` to fine-tune on hand labels |

**Run budget (fill in after the Phase 4 benchmark):**

| | Runs | Seeds | Est. min/epoch (laptop) | Est. min/epoch (2nd device) | Total |
|-|------|-------|------------------------|-----------------------------|-------|
| E1–E3 (U-Net) | 3 | 3 | _bench_ | _bench_ | |
| E4 (DeepLabV3+) | 1 | 3 | _bench_ | _bench_ | |
| E5 (SegFormer-b0) | 1 | 3 | _bench_ | _bench_ | likely needs GPU |
| E6 (RQ3) | 1 | 1–3 | — | _bench_ | GPU |

Rough guess before benchmarking: a U-Net ResNet34 on ~100 chips at 256×256 crops is a few minutes per epoch on the laptop CPU, so about an hour or more per run. Run seeds overnight, or on the second device.

**Done when**
- [ ] Every row in the ROADMAP experiment matrix (E1–E5) has test results in `outputs/results.csv`
- [ ] Best checkpoints are copied off the laptop (Drive / second device)

---

### Phase 6 — Evaluation + error analysis · Week 8 · Laptop

**Software:** pandas, matplotlib.

**Build**

| File | Contents |
|------|----------|
| `src/evaluate.py` | CLI: `python -m src.evaluate --run outputs/e1_unet_s1_s0 --split test [--tta]`<br>`predict_dataset(model, dl, device, tta=False) -> dict[chip_id, (pred, target)]`<br>`per_chip_metrics(preds) -> pd.DataFrame` (IoU/F1/P/R + water % per chip)<br>`per_country_metrics(per_chip_df) -> pd.DataFrame` (stands in for the missing Bolivia held-out split)<br>`flood_only_mask(pred, jrc) -> np.ndarray` (only if `JRCWaterHand` was fetched)<br>Writes `outputs/<run>/per_chip.csv` and appends to `results.csv` |
| `src/viz/plots.py` (add) | `error_map(pred, target) -> rgb` (TP, FP, FN, NoData in distinct colors)<br>`qualitative_grid(chip_ids, runs) -> Figure` (input \| ground truth \| prediction \| error per model)<br>`best_worst_chips(per_chip_df, k=3)`<br>`results_bar_chart(agg_df, metric="iou")`<br>`save_fig(fig, name)` (300 dpi PNG + PDF to `outputs/figures/`) |
| `notebooks/03_results_figures.ipynb` | Builds every figure from the CSVs and checkpoints, so it can be re-run from scratch |
| `docs/findings.md` | Bullet-point answers per RQ, plus the error themes (smooth surfaces, radar shadow, clouds, thin rivers, permanent water). In `docs/` rather than the gitignored `outputs/`, so it's versioned |
| `src/analysis.py`, `scripts/evaluate_all.py` | Stack per-chip CSVs across runs; paired bootstrap over chips for "is A really better than B?"; batch per-chip evaluation of every run |

**Tests:** `tests/test_evaluate.py`: per-chip metrics summed back up match the global `SegMetrics`; `error_map` colors the right pixels.

**Done when**
- [ ] The final table and every figure come from code
- [ ] `outputs/findings.md` is written

---

### Phase 7 — Indonesia case study · Weeks 9–10 · Laptop + Google Earth Engine (cloud)

**Software:** `earthengine-api`, `geemap`, rasterio, QGIS (optional labels).

**Build**

| File | Contents |
|------|----------|
| `configs/indonesia_events.yaml` | Per event: `name`, `bbox [lon_min, lat_min, lon_max, lat_max]`, `before` / `during` / `after` date windows, `orbit: ASCENDING\|DESCENDING` (e.g. Jakarta Jan 2020, Demak 2024; check dates against BNPB or the news) |
| `src/gee/export_indonesia.py` | `init_ee(project: str)`, `get_aoi(event) -> ee.Geometry`<br>`s1_collection(aoi, start, end, orbit) -> ee.ImageCollection` (`COPERNICUS/S1_GRD`, IW, VV+VH, one orbit direction)<br>`pick_image(coll, target_date) -> ee.Image` (closest date, mosaicked over the AOI)<br>`export_to_drive(img, name, aoi, scale=10, crs="EPSG:4326")`<br>`s2_collection(aoi, start, end, max_cloud)` (optional, to show cloud cover for RQ1)<br>CLI: `python -m src.gee.export_indonesia --event jakarta_2020` |
| `src/predict.py` | `tile_raster(arr, tile=512, overlap=64) -> tuple[list[np.ndarray], list[tuple[int,int]]]`<br>`stitch_tiles(preds, offsets, shape, tile, overlap) -> np.ndarray` (averages probabilities in overlaps)<br>`predict_geotiff(run_dir, in_path, out_path, threshold=0.5)` (same `clean_sar` + training normalization; writes a mask that keeps CRS and transform)<br>`water_area_km2(mask, transform) -> float`, `flooded_area_km2(during, before, transform) -> float`<br>CLI: `python -m src.predict --run outputs/<best> --input data/indonesia/jakarta_during.tif` |
| `src/viz/maps.py` | `overlay_mask(sar_img, mask, color)`, `plot_before_during_after(paths, masks) -> Figure`, `flood_change_map(before, during)` (new water vs. permanent water) |
| Optional labels | 10–20 chips hand-labeled in QGIS → `data/indonesia/labels/`, scored with `metrics.py` |

**Tests:** `tests/test_predict.py`: tile → stitch on a synthetic array gives back the original (identity model); the output GeoTIFF profile (CRS, transform, shape) matches the input; area on a synthetic mask with a known pixel size is correct.

**Built so far (2026-12-05):** the events config, the GEE export (`--list`, `--dry-run`, `--s2`, `--jrc`; every export of an event is on one shared pixel grid), the tiled `src.predict` (seed ensembles, `--before-mask` / `--permanent` change maps, km² on the sphere for EPSG:4326) and `src/viz/maps.py`, plus 30 tests in `tests/test_predict.py`. A 512 px tile reproduces `src.evaluate` on Sen1Floods11 test chips. Not yet run against Earth Engine: that needs the GEE project, and the event dates are still `verified: false`.

**Done when**
- [x] Georeferenced prediction GeoTIFFs exist for at least one event
- [x] A before/during figure and a flooded-km² estimate are produced

**Third and fourth events (2026-12-07): Central Kalimantan (`kalteng_2021`, Kahayan, Nov 2021) and West Kalimantan (`kalbar_2021`, Sintang, Oct–Nov 2021, the hard case for radar).** These use the same pipeline. The Demak susceptibility model transfers to all three Kalimantan floods (see `docs/findings.md`, Phase 7d). The website shows four events.

**Second event (2026-12-07): South Kalimantan, January 2021** (`kalsel_2021`). Scenes are downloaded straight to the laptop with `export_indonesia --local` (no Drive), and processed with `scripts/run_case_study.py`, which works for any configured event. The Demak-trained susceptibility model is tested there with `src.susceptibility --transfer-to kalsel_2021`. The website shows both events as tabs.

**Extension (2026-12-06): flood susceptibility.** `src/gee/terrain.py` fetches 30 m terrain, drainage, land-cover and water-history features (`--fetch` writes them locally, no Drive). `src/susceptibility.py` trains logistic regression and a small U-Net on wave-1 flooding, then scores the prediction of wave 2 with spatial cross-validation. Shown on the website's "Flood risk" section.

**Status (2026-12-06): done for Demak 2024.** 15 exports on one grid (6 S1 dates, 4 S2 + cloud, JRC), E1/E2 ensembles run on Colab via `notebooks/04_indonesia_case_study.ipynb`; wave 1 added 87.9 km² of new flood water. Outputs are in `outputs/demak_2024/` and `outputs/figures_Demak/`; the write-up is in `docs/findings.md`. Jakarta 2020 is left unverified (optional).

---

### Phase 8 — Packaging + presentation · Week 11 · Laptop

**Software:** Gradio (optional).

**Build**

| File | Contents |
|------|----------|
| `app/demo.py` (optional) | `load_best_model(run_dir)`, `predict_chip(file) -> (overlay_image, stats_text)`, a Gradio interface with sample chips from `app/samples/` |
| `scripts/reproduce.ps1` (+ `.sh`) | fetch → stats → baselines → run grid → evaluate → figures, one command per step |
| `README.md` | Overview, setup (§2.2), data tiers (§2.4), train/eval/predict commands, results table, sample figures, compute notes |
| Cleanup | Remove dead configs/code, pin `requirements.txt`, final `pytest` |

**Built so far (2026-12-06):** a local presentation website replaces the Gradio demo (`app/`, see `app/README.md`). `python -m app.build_assets` pre-renders the results and the Demak map layers; `python -m app.server` serves the site and runs the trained seed ensembles live (test chips with scores against the labels, or an uploaded S1/S2 GeoTIFF with km² and a mask download). It needs no internet. Tests are in `tests/test_site.py`.

**Done when**
- [ ] A fresh clone + README reproduces the main results on the working tier
- [ ] All report and slide figures are in `outputs/figures/`

---

## 5. Timeline

About 11 weeks of work plus 1 week of buffer. **Re-fit this to the real submission deadline** once it's known.

| Week | Phase | Milestone |
|------|-------|-----------|
| 1 | 0 → 1 | Environment works, GEE registration sent, dev tier downloaded |
| 2 | 1 → 2 | EDA done, norm stats saved, dataset class started |
| 3 | 2 → 3 | Data pipeline tested; metrics + Otsu/all-dry baselines recorded |
| 4 | 4 | Model factory, losses, training loop; overfit-one-batch passes |
| 5 | 4 | First real U-Net run beats Otsu; resume works; **benchmark → pick compute tier** |
| 6 | 5 | Working tier fetched; E1–E3 (RQ1) running |
| 7 | 5 | E4–E5 (RQ2) done; seeds complete |
| 8 | 6 | Evaluation, figures, `findings.md` |
| 9 | 7 | GEE exports for the chosen event(s) |
| 10 | 7 | Tiled prediction, flood maps, area estimate |
| 11 | 8 | README, cleanup, demo (optional), final figures |
| 12 | buffer | Slippage, RQ3 if ahead of schedule |

**Minimum viable path** (if time runs short, matching ROADMAP): Phases 0–6, RQ1 only, U-Net only. That's roughly weeks 1–6 plus a short Phase 6.

---

## 6. Working conventions

- **Config-driven:** no hyperparameters hard-coded in `train.py`; every run saves a frozen `config.yaml` next to its checkpoints.
- **Run naming:** `outputs/<exp_name>_s<seed>/` with `best.pt`, `last.pt`, `config.yaml`, `tb/`, `per_chip.csv`, `done.flag`.
- **Small first:** every new module is tried with `--subset 8` on `data/dev` before any long run.
- **Data hygiene:** normalization stats come from the **training split of the current tier only**; the test list is fixed; NoData (`-1`) is ignored in **both** loss and metrics.
- **Git:** commit at the end of each phase (and after each working module); `data/` and `outputs/` never go into the repo.
- **Backups:** copy best checkpoints and `results.csv` off the laptop after each experiment batch.
- **Claude Code sessions:** start by naming the phase and pasting its "Done when" list; ask for tests with every core module.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Small test set gives noisy, unreliable scores | Use a working-tier test set of ~30 chips, 3 seeds, report mean ± std and per-chip spread |
| Changing subset sizes reshuffles the test chips | Per-split RNG + `--test-from` in the fetch script (Phase 1) |
| CPU training too slow | 256 crops, small batch, overnight runs, benchmark early (Phase 4), second device, then Colab |
| Disk space (~16.6 GB free) | Subsets only, best + last checkpoints only, check `manifest.json` MB before scaling up |
| GEE approval takes a while | Register in Phase 0 |
| S2 cloud cover on Indonesian events | Expected; it supports RQ1. S1 is the main input for the case study |
| SegFormer memory or speed on CPU | Use `mit-b0`, 256 crops; move to a GPU tier if needed |
| Colab disconnects | `last.pt` every epoch + `--resume`; `run_grid.py` skips finished runs |
| Bucket paths change | The fetch script already prints a clear error; update `BASE`/`DATA_DIR` |
