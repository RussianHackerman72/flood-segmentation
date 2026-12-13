# Handoff: Flood Segmentation project (COMP6826, BINUS)

_Written 2026-12-05 on the first laptop (X1 Carbon, CPU-only), so work can continue on another device. It is meant to be read by me and by Claude on the new machine. Paste section 12 into Claude to get it up to speed._

---

## 1. Where we are, in one paragraph

Phases 0–5 are **done and committed**. Phase 6 (evaluation and error analysis) is **built, tested and written up, but not committed yet**:
- I still need to look it over and run `notebooks/03_results_figures.ipynb` to generate the final figures.
- Next comes Phase 7 (Indonesia case study with Google Earth Engine), then Phase 8 (packaging/presentation).

All training so far was done on **Google Colab (T4)**. The laptop has only been used for code, tests and CPU inference.

| Phase | What | Status | Commit |
|---|---|---|---|
| 0 | Project setup | ✅ | `47074fc` |
| 1 | Data acquisition + EDA | ✅ | `5fc8b35` |
| 2 | Data pipeline | ✅ | `486a172` |
| 3 | Metrics + baselines | ✅ | `cefaeb6` |
| 4 | Training framework + first U-Net | ✅ | `5c73cb9` |
| 5 | Experiments E1–E5 × 3 seeds (Colab) | ✅ | `af45860` |
| 6 | Evaluation, error analysis, figures | 🟡 built, **uncommitted**, awaiting review | none yet |
| 7 | Indonesia case study (GEE) | ⏳ next | none |
| 8 | Packaging + presentation | ⏳ | none |
| RQ3 | Weak labels (stretch goal) | optional | none |

---

## 2. The project

Pixel-level flood/water segmentation on **Sen1Floods11** (HandLabeled chips, 512×512).

- **RQ1:** which input works best: Sentinel-1 SAR (S1), Sentinel-2 optical (S2), or S1+S2?
- **RQ2:** which architecture works best: U-Net, DeepLabV3+ or SegFormer?
- **RQ3 (stretch):** do weak labels help?
- **Case study:** apply the best model to an Indonesian flood (e.g. Jakarta Jan 2020, Demak 2024).

Key documents in the repo:
- `ROADMAP.md`: original research outline (don't edit).
- `CODE_ROADMAP.md`: the code plan, phase by phase, with files, functions and "done when" checklists. **The source of truth for what to build next.**
- `docs/findings.md`: results and interpretation so far (Phase 6).
- `README.md`: setup.

---

## 3. Moving the project to the new device

There is **no GitHub remote yet** (on hold by my choice), so the repo only exists in this folder. Copy it with a USB drive or cloud sync, using one of the options below.

**Option A, simplest: copy the whole folder, but leave out `.venv/`.** A virtual environment isn't portable between machines, so rebuild it there (section 4). You can also skip `.pytest_cache/` and `flood_segmentation.egg-info/`.

| Folder | Size | Needed? |
|---|---|---|
| code (`src/`, `scripts/`, `configs/`, `tests/`, `notebooks/`, `docs/`, root files, `.git/`) | small | **yes** |
| `data/work/` | ~600 MB | yes for Phase 6/7, or re-download (below) |
| `data/dev/` | ~90 MB | only for the quick tests and the EDA notebook; re-downloadable |
| `data/processed/` | tiny | yes (normalization stats; can be recomputed) |
| `outputs/` | ~2 GB | yes: trained checkpoints, `results.csv`, per-chip CSVs. **Not re-creatable without retraining.** |

**Option B, lighter:** copy the code plus `outputs/` and re-download the data on the new device:
```bash
python scripts/fetch_subset.py --out data/work --train 100 --valid 30 --test 30 --layers JRCWaterHand S1OtsuLabelHand
python scripts/fetch_subset.py --out data/dev
python -m src.data.stats --root data/work --out data/processed/norm_stats_work.json
python -m src.data.stats --root data/dev --out data/processed/norm_stats_dev.json
```
The fetcher uses a separate random generator per split, so it picks the **same chips** every time. The fixed list is in `configs/tiers/work_chips.json`; check it matches after downloading.

> Everything from Phase 6 on needs `outputs/`. At minimum, keep for each run in `outputs/e*_s*/`: `best.pt`, `config.yaml`, `history.csv`, `summary.json` and `per_chip_*.csv`, plus `outputs/results.csv`.

`git status` will show the uncommitted Phase 6 files. That's expected: see section 7.

---

## 4. Setting up the new device

Python **3.11** (the first laptop uses 3.11.9). In PowerShell, from the project folder:

```bash
python -m venv .venv
```
```bash
.\.venv\Scripts\Activate.ps1
```
```bash
python -m pip install --upgrade pip
```
Then install torch:
- **CPU-only machine:**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ```
- **NVIDIA GPU:** use the CUDA install command from pytorch.org instead. The code picks CUDA automatically and turns on mixed precision only on CUDA.

Then the project itself:
```bash
pip install -r requirements.txt
```
```bash
pip install -e .
```
Register the Jupyter kernel. The notebooks expect a kernel named **flood-seg**:
```bash
python -m ipykernel install --sys-prefix --name flood-seg --display-name flood-seg
```
Check the setup:
```bash
python scripts/check_env.py
```
```bash
pytest
```
Expect **108 tests passing** (takes about 2 minutes on CPU). Versions are pinned in `requirements.txt` (smp 0.5.0, rasterio 1.4.4, albumentations 2.0.8, numpy 2.4.6, pandas 3.0.6…). The first laptop runs torch 2.14.1 (CPU build).

Optional: `data/` and `outputs/` can live elsewhere if you set `FLOOD_DATA_ROOT` / `FLOOD_OUTPUT_ROOT`.

---

## 5. What was built, phase by phase (key decisions)

**Phase 0: setup.**
- Repo skeleton, pinned requirements, `pyproject.toml` (installs `src` as a package).
- `src/utils/` holds seed, device and config helpers. Configs deep-merge an experiment YAML onto `configs/base.yaml`, and paths go through `resolve_path`.
- `.gitignore` anchors `/data/` and `/outputs/`. An unanchored `data/` pattern used to hide `src/data/`.

**Phase 1: data.**
- `scripts/fetch_subset.py`: my original subset script, upgraded. It uses only the Python standard library and HTTPS. It added `--layers`, a separate random generator per split, and `manifest.json`.
- `src/data/io.py` (`ChipRecord`, `load_split`), `src/data/stats.py` (normalization stats computed from **train only**), `src/viz/plots.py`, `notebooks/01_eda.ipynb`.
- Data facts:
  - **S1:** 2 bands (VV, VH), float32 in dB, NaN = NoData.
  - **S2:** 13 bands, int16, 0 = NoData.
  - **Labels:** −1 = NoData, 0 = dry, 1 = water.
  - **JRCWaterHand:** 1 = permanent water.
- **Data tiers:**
  - **dev:** 16/4/4 chips, used for tests and quick checks.
  - **work:** 100/30/30 chips, used for all real experiments.

**Phase 2: pipeline.**
- `preprocess.py`: mark invalid pixels → clip (SAR to [−30, 5] dB) → normalize → set invalid pixels to 0.
- `transforms.py`: flips, 90° rotations and 256 px random crops for training (albumentations).
- `dataset.py` (`Sen1Floods11Dataset`, inputs `s1|s2|s1s2`) and `loaders.py`. Training never loads the test split.

**Phase 3: metrics and baselines.**
- `src/metrics.py`: water-class IoU/F1/P/R that ignore NoData, computed from **counts summed over the whole dataset** (never averaged per batch or chip). NaN when undefined.
- `src/baselines.py`: global Otsu threshold on VH after a **9×9 median despeckle** (main baseline), plus per-chip Otsu, all-dry and the dataset's provided Otsu masks.
- `src/results.py`: one shared `outputs/results.csv`, one row per (exp, seed, tier, split), plus `aggregate()` for mean ± std.

**Phase 4: training.**
- `src/models/factory.py` (smp U-Net / DeepLabV3+ with ResNet34, SegFormer with MiT-B0; any number of input channels; output is `[B,1,H,W]` logits).
- `src/losses.py`: masked Dice + BCE, **always computed in float32** to avoid an fp16 overflow.
- `src/engine.py`, `checkpoint.py` (`last.pt`/`best.pt`, `--resume`), `optim.py` (AdamW, cosine schedule), `train.py` CLI.
- Early stopping on val IoU with **patience 12**, 40-epoch cap.
- A first local E1 run reached val IoU 0.608, beating Otsu (0.539).

**Phase 5: experiments (all trained on Colab).**
- `scripts/run_grid.py` (configs × seeds; skips/resumes runs; evaluates valid + test; deletes `last.pt` once a run is done).
- `src/evaluate.py`, `scripts/make_bundle.py` (zips the code for Drive), `notebooks/colab_experiments.ipynb`, `requirements-colab.txt`.
- E1 S1, E2 S2 and E3 S1+S2 all use U-Net.
- The E4 DeepLabV3+ and E5 SegFormer input was chosen on **mean valid IoU**: **S1+S2** (0.775 vs S2 0.769 vs S1 0.592).
- 3 seeds each: 42, 0, 1.

**Phase 6: evaluation (uncommitted, see section 7).**
- `src/evaluate.py` now writes `outputs/<run>/per_chip_<split>.csv`. The file has per-chip counts, water/NoData/permanent-water fractions and **flood-only** scores, which ignore JRC permanent water. It also has optional flip test-time augmentation (TTA).
- `src/analysis.py` gathers the per-chip CSVs across runs and runs a **paired bootstrap over chips**, which gives a 95% interval on the IoU difference between two experiments.
- `scripts/evaluate_all.py` writes the per-chip CSVs for all 15 runs. It has already been run, and it reproduces `results.csv` to within 0.0001.
- Plot functions added to `src/viz/plots.py`:
  - error maps (TP blue, false alarm orange, missed water aqua)
  - qualitative grid, best/worst chips
  - bar charts and per-country charts, per-chip scatter
  - `save_fig` (300 dpi PNG + PDF to `outputs/figures/`)
- `notebooks/03_results_figures.ipynb` builds every table and figure. **Not run yet.**
- `docs/findings.md` holds the full write-up.

---

## 6. Results so far (working tier, mean ± std over 3 seeds)

| Experiment | Valid IoU | Test IoU | Test flood-only IoU |
|---|---|---|---|
| Otsu VH, 9×9 median (baseline) | 0.539 | 0.486 | n/a |
| E1 U-Net · S1 | 0.592 ± 0.011 | 0.519 ± 0.008 | 0.462 |
| E2 U-Net · S2 | 0.769 ± 0.012 | 0.774 ± 0.013 | 0.746 |
| E3 U-Net · S1+S2 | 0.775 ± 0.002 | 0.769 ± 0.015 | 0.738 |
| E4 DeepLabV3+ · S1+S2 | 0.761 ± 0.002 | 0.744 ± 0.016 | 0.711 |
| E5 SegFormer-B0 · S1+S2 | 0.776 ± 0.004 | 0.769 ± 0.001 | 0.740 |

**Headline conclusions (paired bootstrap):**
- **RQ1:** S2 ≫ S1, by about +0.18 IoU on valid and +0.25 on test, clearly outside the noise. S1+S2 ≈ S2 (no measurable gain from fusion). S1 still beats Otsu.
- **Big caveat for RQ1:** hand labels are NoData under clouds, so the cloudy areas where S2 fails are never scored. That inflates S2's advantage, and it matters for monsoon-season Indonesia.
- **RQ2:** U-Net ≈ SegFormer (tie), and SegFormer does it with **3.7 M vs 24.4 M parameters**. DeepLabV3+ is slightly but consistently worse (about −0.02).
- **Error themes:** small or scattered water (<1% of the chip) is the main failure mode. Permanent water is easy. S1 gives false alarms on smooth dry surfaces.
- **Limitations:** 30 test chips (differences under ~0.02 aren't claimable), cloud bias, no held-out region (per-country breakdown used instead), one shared training recipe for all models.

Details: `docs/findings.md`.

---

## 7. Open items right now (do these first)

1. **Review Phase 6** (uncommitted files):
   - modified: `CODE_ROADMAP.md`, `src/evaluate.py`, `src/viz/plots.py`
   - new: `docs/findings.md`, `notebooks/03_results_figures.ipynb`, `scripts/evaluate_all.py`, `src/analysis.py`, `tests/test_evaluate.py`
2. **Run `notebooks/03_results_figures.ipynb`** with the `flood-seg` kernel, top to bottom.
   - It writes the figures and tables to `outputs/figures/`.
   - Section 7 of the notebook runs 4 models on 5 chips on CPU, about a minute.
   - It needs the per-chip CSVs in `outputs/e*_s*/`, which are already there. If they're missing, run `python scripts/evaluate_all.py` first (~25 min on CPU).
3. **Commit Phase 6** once happy. Commit message style: `Phase 6: evaluation, error analysis and figures`. **No Claude co-author or attribution lines.**
4. **Decide two things before Phase 7:**
   - **Model to carry forward:** SegFormer-B0 (smaller and steadier) or U-Net (more standard). They tie on accuracy.
   - **Input for Indonesia:** S1-only is the operationally honest choice under cloud. S1+S2 only where a cloud-free S2 scene exists. Note there's no trained S1 SegFormer, only the S1 U-Net (E1). An S1 SegFormer would need one more Colab run.
5. **Google Earth Engine registration** (noncommercial, needs a Google Cloud project). This is **my task** and blocks Phase 7. Start it early, since approval can take time.

---

## 8. What's next

**Phase 7: Indonesia case study** (full spec in `CODE_ROADMAP.md` under "Phase 7"):
- `configs/indonesia_events.yaml`: events with bbox, before/during/after dates and orbit direction. Check the dates against BNPB or the news.
- `src/gee/export_indonesia.py`: export Sentinel-1 GRD (IW, VV+VH, one orbit direction) and optionally Sentinel-2 with cloud %, to Drive as GeoTIFF.
- `src/predict.py`: tile → predict → stitch, with overlap averaging. Apply the same preprocessing and train stats. Write a georeferenced mask, plus `water_area_km2` / `flooded_area_km2`.
- `src/viz/maps.py`: before/during/after figures and a flood change map.
- Tests: tile/stitch round trip, GeoTIFF profile preserved, area math.
- Optional: 10–20 hand-labelled chips in QGIS for a sanity score.
- New dependencies: `earthengine-api`, `geemap` (in `requirements-optional.txt`).

**Phase 8: packaging:**
- optional Gradio demo (`app/demo.py`)
- `scripts/reproduce.ps1`
- README usage/results sections, final `pytest`, dead-code pass

**RQ3 (stretch):** a small WeaklyLabeled sample, a `labels: weak` option, and `train.py --init-from` (already exists) for fine-tuning.

Timeline: the original plan was about 11 weeks plus a buffer. Re-fit it to the real submission deadline (not yet recorded in the repo).

---

## 9. How we work (preferences: follow these)

- **Phase by phase.** After each phase, stop, report what was built and the results, and **wait for my go-ahead** before the next phase. I usually say "review first", then "commit and continue".
- **Never add Claude as co-author or contributor:** no `Co-Authored-By`, no "Generated with Claude" in commits or PRs. Git author is `RussianHackerman72`.
- **I run the notebooks myself.** Claude edits or builds notebooks but doesn't execute them, to save usage. Plain scripts (tests, evaluation) are fine to run.
- **Heavy training goes to Google Colab,** run by me, one experiment at a time, **3 seeds** (42 0 1). The laptop is for code, tests and light CPU inference only.
- **Use only subsets of Sen1Floods11** (never the full dataset or WeaklyLabeled on a laptop).
- **Choose on valid, report test.** Never pick anything using the test split.
- **GitHub repo: on hold** until I say otherwise.

---

## 10. Colab workflow (for any new training run)

1. On the PC, build the code bundle:
   ```bash
   python scripts/make_bundle.py
   ```
   This writes `outputs/colab/flood-seg-code.zip`. Upload it to Drive as `MyDrive/flood-seg/flood-seg-code.zip`, replacing the old one.
2. Open `notebooks/colab_experiments.ipynb` in Colab with a T4 GPU.
3. Run cells 1–5 every session: GPU check, Drive mount, unpack code, pip install + env vars, fetch data + verify chips + stats.
4. Cell 6: set `EXP = '<config name>'`, `SEEDS = '42 0 1'` and optionally `INPUTS`, then run. Runs resume after a disconnect, and finished runs are skipped.
5. Cell 7: results table. Cell 8: TensorBoard.
6. Outputs go to `MyDrive/flood-seg/outputs/`.
   - Download only the new run folders plus `results.csv`.
   - Merge into the local `outputs/`, keeping the existing rows. Back up `results.csv` first.
   - Watch out for Drive zips that nest everything under `outputs/outputs/`.

Typical run times on a T4: about 1.5–7.5 min per run.

---

## 11. Gotchas we already hit

- **Jupyter kernel:** use the `flood-seg` kernel. A bare `jupyter` on PATH may point at a different Python. To run a notebook from the shell:
  ```bash
  .venv\Scripts\python.exe -m nbconvert --to notebook --execute <nb> --inplace
  ```
  (Remember that I run notebooks myself, see section 9.)
- **PyYAML** reads `1e-3` as a string; the config loader falls back to float. Writing `0.001` is safest.
- **Mixed precision on GPU:** the loss must stay in float32 (already handled in `src/losses.py`).
- **Test chip `Ghana_83483`** is 100% NoData, and two Ghana test chips have no water. Their per-chip IoU is NaN, which is correct.
- **Results on CPU vs GPU** differ by ≤0.0001 IoU (mixed precision); that's expected.
- **`outputs/` is gitignored,** which is why the findings live in `docs/`.
- **Backups of results.csv** exist: `outputs/results_before_merge.csv`, `results_colab.csv`, `results_before_e45.csv`. Delete them once you're confident in `results.csv`.

---

## 12. Prompt to paste into Claude on the new device

> I'm continuing my COMP6826 flood-segmentation project on a new device. Please read `HANDOFF.md`, `CODE_ROADMAP.md` and `docs/findings.md` in this folder first.
> - We're at the end of Phase 6: it's built but uncommitted, waiting for my review, and I still need to run `notebooks/03_results_figures.ipynb`.
> - Follow the working preferences in HANDOFF.md section 9 exactly: phase by phase with a stop for review after each, no Claude attribution in commits, I run the notebooks, training happens on Colab.
> - First, check that the environment is set up (section 4) and that `pytest` passes. Then tell me what's left before Phase 7.
