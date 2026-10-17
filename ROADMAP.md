# Flood Segmentation from Satellite Imagery — Coding Roadmap

**Course:** COMP6826 Deep Learning (BINUS) — Final Project
**Working title:** Cloud-Robust Flood Segmentation for Indonesia: Comparing SAR, Optical, and Fused Inputs Across CNN and Transformer Models

This file is the plan for the coding side of the project. Work through it **one phase at a time**: finish a phase's "Done when" checklist before starting the next.

---

## 1. Project summary

Train deep learning models that take a satellite image chip and output a **pixel-level water/flood mask**. Train and evaluate on the global **Sen1Floods11** dataset, then apply the best model to a **real Indonesian flood event** using Sentinel-1 imagery from Google Earth Engine.

### Research questions

| ID | Question | Status |
|----|----------|--------|
| RQ1 | Which input works best: Sentinel-1 (SAR) only, Sentinel-2 (optical) only, or S1+S2 fused? | **Core** |
| RQ2 | How do U-Net, DeepLabV3+, and SegFormer compare? | **Core** |
| RQ3 | Does pretraining on weak (auto-generated) labels, then fine-tuning on hand labels, beat training on hand labels alone? | Stretch |

**Minimum viable project:** Phases 0–6 with RQ1 only, using U-Net.

---

## 2. Tech stack

### Environment
- **Python** 3.10+
- **Compute:** Google Colab or Kaggle Notebooks (free GPU) for training; local machine for code and data exploration
- **Version control:** Git + GitHub (large data and model weights stay out of the repo)

### Libraries

| Purpose | Library |
|---------|---------|
| Deep learning | `torch`, `torchvision` |
| Segmentation models (U-Net, DeepLabV3+) | `segmentation-models-pytorch` |
| Transformer model (SegFormer) | `transformers` (Hugging Face), or `segmentation-models-pytorch` if your installed version includes SegFormer |
| Reading GeoTIFFs | `rasterio` |
| Arrays and tables | `numpy`, `pandas` |
| Augmentation | `albumentations` |
| Metrics | `torchmetrics` |
| Classical baseline (Otsu) | `scikit-image` |
| Plots and figures | `matplotlib` |
| Experiment tracking | `tensorboard` (simple) or `wandb` (nicer dashboards) |
| Config files | `pyyaml` |
| Dataset download | `gsutil` (Google Cloud SDK) or `google-cloud-storage` |
| Indonesia imagery | `earthengine-api`, `geemap` |
| Progress bars | `tqdm` |
| Tests | `pytest` |
| Demo app (optional) | `gradio` or `streamlit` |

### Accounts needed
- Google account with **Google Earth Engine** access (register for noncommercial/research use) — needed in Phase 7
- GitHub
- Optional: Weights & Biases

---

## 3. Repository structure

```
flood-segmentation/
├── README.md
├── ROADMAP.md               # this file
├── requirements.txt
├── configs/
│   ├── base.yaml            # shared defaults
│   └── experiments/         # one YAML per experiment run
├── data/                    # gitignored
│   ├── raw/                 # Sen1Floods11 as downloaded
│   ├── processed/           # normalization stats, cached arrays
│   └── indonesia/           # GEE exports for the case study
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline_otsu.ipynb
│   └── 03_results_figures.ipynb
├── src/
│   ├── data/
│   │   ├── dataset.py       # PyTorch Dataset for Sen1Floods11
│   │   ├── transforms.py    # normalization + augmentation
│   │   └── download.py
│   ├── models/
│   │   └── factory.py       # build model from config name
│   ├── losses.py            # Dice + BCE, NoData masking
│   ├── metrics.py           # IoU, F1, precision, recall (NoData ignored)
│   ├── train.py             # training loop / CLI entry point
│   ├── evaluate.py          # test-set evaluation
│   ├── predict.py           # inference on arbitrary GeoTIFFs
│   └── gee/
│       └── export_indonesia.py
├── scripts/                 # shell helpers (download, run experiment grid)
├── outputs/                 # gitignored: checkpoints, logs, predictions
└── tests/
```

---

## 4. Phases

### Phase 0 — Setup

**Goal:** A working environment and repo skeleton.

Tasks
- Create the repo with the structure above and a `.gitignore` covering `data/`, `outputs/`, checkpoints, and `.env`
- Write `requirements.txt`; confirm everything installs both locally and on Colab
- Add a small Colab bootstrap cell/notebook: clone the repo, install requirements, mount Google Drive for data and checkpoints
- Set a global random seed utility (Python, NumPy, PyTorch)

Done when
- [ ] `pip install -r requirements.txt` works locally and on Colab
- [ ] `python -c "import torch, rasterio, segmentation_models_pytorch"` runs, and Colab reports a GPU

---

### Phase 1 — Data acquisition and exploration

**Goal:** Have the data and understand it before writing any model code.

Tasks
- Download the **HandLabeled** folder first (S1Hand, S2Hand, LabelHand, JRCWaterHand, S1OtsuLabelHand) plus the split CSV files. Only download WeaklyLabeled later, if doing RQ3. Official source: `gs://sen1floods11` (see the Sen1Floods11 GitHub README)
- Write `src/data/download.py` (or a shell script) so the download is reproducible
- EDA notebook (`01_eda.ipynb`):
  - Band counts, dtypes, value ranges for S1 (VV, VH in dB) and S2
  - Label value distribution: `-1` = NoData, `0` = not water, `1` = water
  - **Class imbalance:** % water pixels per chip and overall
  - NaN / inf / NoData frequency in S1 and S2
  - Visualize ~10 chips side by side: S1 VV, S1 VH, S2 RGB, label
  - Confirm the train/val/test split sizes; check whether a separate held-out region test split (e.g. Bolivia) is included

Done when
- [ ] Hand-labeled data and splits are on disk (and backed up on Google Drive)
- [ ] EDA notebook shows sample visualizations and the class-imbalance numbers
- [ ] Per-channel normalization stats (mean/std, or clip ranges) computed **from the training split only** and saved to `data/processed/`

---

### Phase 2 — Data pipeline

**Goal:** A clean, tested PyTorch `Dataset` that can serve any input combination.

Tasks
- `Sen1Floods11Dataset` with a config option `inputs: s1 | s2 | s1s2`
  - S1: 2 channels (VV, VH)
  - S2: start with B2, B3, B4, B8 (Blue, Green, Red, NIR); optionally test more bands later
  - S1+S2: concatenate channels (early fusion)
- Preprocessing
  - Replace NaN/inf with a fill value; clip outliers (e.g. SAR dB to a fixed range)
  - Normalize per channel with the saved training stats
- Labels: keep `-1` pixels in the mask so the loss and metrics can ignore them
- Augmentation (train only): horizontal/vertical flips, 90° rotations. Apply the same transform to image and mask. Avoid color jitter on SAR
- Optional: random crops (e.g. 256×256) for speed; evaluate on full 512×512 chips
- Unit tests: output shapes, dtypes, no NaNs after preprocessing, mask values in {-1, 0, 1}

Done when
- [ ] One batch loads for each of `s1`, `s2`, `s1s2` with correct shapes
- [ ] `pytest` passes
- [ ] A visual sanity check shows augmented image and mask still aligned

---

### Phase 3 — Baselines

**Goal:** Numbers to beat before training anything fancy.

Tasks
- **Classical baseline:** Otsu thresholding on the S1 VH band. The dataset already provides these masks (`S1OtsuLabelHand`); score them on the test split with the same metrics code
- **Trivial baseline:** predict "no water" everywhere — this shows why accuracy is a misleading metric
- Write `src/metrics.py`: IoU, F1, precision, recall for the water class, all **ignoring NoData pixels**. Also compute overall accuracy only to illustrate the imbalance problem

Done when
- [ ] Metric functions have unit tests with hand-computed small examples
- [ ] Baseline scores recorded in a results table (`outputs/results.csv`)

---

### Phase 4 — Training framework + first deep model

**Goal:** A reusable training script and a working U-Net.

Tasks
- `src/models/factory.py`: build a model from a config (architecture, encoder, pretrained weights, input channels, 1 output channel)
- `src/losses.py`: Dice + BCE combined loss with a NoData mask
- `src/train.py`
  - Reads a YAML config
  - AdamW optimizer, cosine or ReduceLROnPlateau scheduler
  - Mixed precision (`torch.cuda.amp`) to fit Colab memory
  - Validation every epoch; save the best checkpoint by **validation water IoU**
  - Early stopping
  - Log loss, IoU, F1, and sample prediction images to TensorBoard/W&B
  - **Resume from checkpoint** (Colab sessions disconnect)
- Baseline deep model: **U-Net, ResNet34 encoder, ImageNet weights, S1 input**
  - Handle the channel mismatch (2 channels vs. 3 for ImageNet); `segmentation-models-pytorch` supports custom `in_channels`

Done when
- [ ] The model can **overfit a single batch** to near-perfect IoU (sanity check)
- [ ] A full training run completes and the U-Net beats the Otsu baseline on validation
- [ ] Training can resume after an interrupted session

---

### Phase 5 — Experiments

**Goal:** Answer the research questions with a controlled comparison.

Rules for fair comparison
- Same splits, same epochs/early-stopping rule, same augmentation, same loss for every run
- Run each configuration with **3 seeds** if time allows; report mean ± std
- One YAML file per experiment in `configs/experiments/`

**Experiment matrix**

| Exp | Model | Input | Labels | Answers |
|-----|-------|-------|--------|---------|
| E1 | U-Net (ResNet34) | S1 | Hand | RQ1, RQ2 |
| E2 | U-Net (ResNet34) | S2 | Hand | RQ1 |
| E3 | U-Net (ResNet34) | S1+S2 | Hand | RQ1 |
| E4 | DeepLabV3+ (ResNet34) | best input from E1–E3 | Hand | RQ2 |
| E5 | SegFormer (small variant) | best input from E1–E3 | Hand | RQ2 |
| E6 | Best model | best input | Weak → Hand fine-tune | RQ3 (stretch) |

Optional extras if time remains: S1 vs. S1+S2 for all three architectures; more S2 bands; test-time augmentation.

Done when
- [ ] Every row in the matrix has test-set results in `outputs/results.csv`
- [ ] Checkpoints for the best model of each experiment are saved to Google Drive

---

### Phase 6 — Evaluation and error analysis

**Goal:** Understand *why* models succeed or fail, not just the scores.

Tasks
- `src/evaluate.py`: test-set metrics per experiment, plus **per-chip** and **per-flood-event/country** breakdowns
- If a held-out region split is available, report it separately (generalization to unseen locations)
- Figures (`03_results_figures.ipynb`)
  - Results table and bar chart across experiments
  - Qualitative grid: input | ground truth | prediction | error map (false positives vs. false negatives in different colors)
  - Best and worst chips per model
- Error analysis themes to look for: SAR confusion with smooth surfaces (roads, tarmac), radar shadow in hills, clouds in S2, thin rivers, permanent vs. flood water
- Optional: subtract the JRC permanent-water layer to report **flood-only** water

Done when
- [ ] Final comparison table and figures are generated by code (re-runnable)
- [ ] A short written summary of findings per research question (bullet points are fine) in `outputs/findings.md`

---

### Phase 7 — Indonesia case study

**Goal:** Show the model working on a real Indonesian flood.

Tasks
- Choose 1–2 events (e.g. Jakarta, January 2020; Demak, Central Java, 2024). Confirm the dates and area from news or BNPB reports
- `src/gee/export_indonesia.py`
  - Use the GEE collection `COPERNICUS/S1_GRD` (IW mode, VV + VH). Sen1Floods11 was built from this same source, so its preprocessing is consistent with the training data
  - Export one image **before** and one **during** the flood (and optionally **after**) for the same area and orbit direction
  - Optionally export Sentinel-2 too, but expect heavy cloud cover — this is part of the story for RQ1
- `src/predict.py`: tile large GeoTIFFs into 512×512 chips with overlap, apply the same normalization as training, run the model, stitch predictions, and save a georeferenced GeoTIFF mask
- Visualize before / during / after flood maps; compute flooded area in km² (water during − water before)
- Optional but valuable: hand-label 10–20 chips of the Indonesian event (e.g. in QGIS) to get real metrics outside the training distribution

Done when
- [ ] Georeferenced prediction maps exist for at least one Indonesian event
- [ ] A before/during comparison figure and a flooded-area estimate are produced

---

### Phase 8 — Packaging and presentation

**Goal:** A reproducible repo and assets for the report and presentation.

Tasks
- README: project overview, setup steps, how to download data, how to train/evaluate/predict, results table, sample figures
- Optional demo app (`gradio`/`streamlit`): upload a chip or pick a sample → show prediction overlay
- Export all final figures at report quality
- Clean up code, remove dead experiments, make sure `pytest` passes

Done when
- [ ] Someone else can clone the repo and reproduce the main results by following the README
- [ ] All figures for the report and slides are in `outputs/figures/`

---

## 5. Expected end result

### Deliverables
1. **Trained models:** U-Net, DeepLabV3+, and SegFormer checkpoints, plus the best overall model
2. **Results table** comparing Otsu, the trivial baseline, and every experiment, with IoU, F1, precision, and recall for the water class
3. **Answers to RQ1 and RQ2** (and RQ3 if attempted), backed by numbers and figures
4. **Indonesia flood maps:** before/during/after for a real event, with a flooded-area estimate
5. **Clean GitHub repo** with configs, scripts, README, and reproducible figures
6. **Optional:** interactive demo

### Realistic performance expectations
These are rough guides from published work on similar data, not guarantees:
- Deep models should clearly beat Otsu thresholding.
- Water IoU for S1-only models is often in the high-0.5 to mid-0.6 range; S2 and S1+S2 usually score higher on clear-sky chips.
- S2 will struggle on cloudy chips — that weakness is a result worth reporting, not a failure.
- Overall pixel accuracy will look very high (>90%) for every model, including the trivial baseline. Do not use it as the headline metric.

---

## 6. Notes for working with Claude Code

- Work phase by phase. At the start of each session, state which phase you're on and paste its "Done when" checklist.
- Ask for tests along with each core module (dataset, metrics, losses).
- Keep every experiment config-driven — no hard-coded hyperparameters in `train.py`.
- Normalization stats come from the **training split only**; never compute them on validation or test data.
- NoData pixels (`-1`) must be ignored in **both** the loss and the metrics.
- Training runs happen on Colab/Kaggle; Claude Code writes and tests the code locally on a small subset (e.g. 8 chips) so it runs fast on CPU.
- Commit after each completed phase.

---

## 7. References
- Bonafilia et al., *Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1*, CVPRW 2020
- Sen1Floods11 code and data access: https://github.com/cloudtostreet/Sen1Floods11
- segmentation-models-pytorch: https://github.com/qubvel-org/segmentation_models.pytorch
- Google Earth Engine Sentinel-1 GRD catalog: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD
