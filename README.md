# Off-road trafficability from satellite data

This project predicts whether a field in Denmark is safe to drive on with a heavy off-road vehicle
on a given day, and estimates the soil strength in kPa (capped at 250 kPa). The model only gets
satellite data: Sentinel-1 radar, Sentinel-2 optical images when the sky is clear, and terrain.

There are three data sets:

- Denmark (the main one): 299,885 patches from all of Denmark, 2017-2026, from Microsoft Planetary
  Computer, which needs no account. Built with `fetch_bulk.py`, `fetch_terrain.py` and
  `build_labels.py` into `data_dk/`. I ran the full pipeline on UCloud (`ucloud/`).
- Funen (my first version): 1,233 clear-day Sentinel-2 patches in `data/`, from the Copernicus Data
  Space (needs `.env`). I keep it to show the leak described below.
- Synthetic: generated satellite-like patches for quick tests. No download needed.

## Setup (Windows, PowerShell)

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
pip install --upgrade pip

# CPU build of torch, so pip doesn't pull in CUDA
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

The versions in `requirements.txt` work with numpy 1.26 and torch 2.3. Newer scikit-learn and pandas
need numpy 2, which breaks torch 2.3.1. On UCloud I used `ucloud/requirements_ucloud.txt`.

## Running it on the Denmark data

On UCloud (Ubuntu terminal job), from the project folder:

```bash
bash ucloud/setup.sh                 # CPU job: download, terrain, labels, clustering
nohup bash ucloud/run_pipeline.sh > outputs/pipeline_log.txt 2>&1 &

bash ucloud/setup.sh gpu             # GPU job: search, evaluation, demo checkpoint
PYTHONUNBUFFERED=1 nohup bash ucloud/run_training.sh > outputs/training_log.txt 2>&1 &
```

Each step picks up where it stopped if the job is restarted. The steps:

1. Patches: `python fetch_bulk.py --out data_dk --start 2017-01-01 --end 2026-10-31`. It picks 640 m
   cells that are at least 80% cropland or grassland (ESA WorldCover 2021), reads Sentinel-1 VV and
   VH on every radar pass, and adds Sentinel-2 if there is a clear image within a day.
2. Terrain: `python fetch_terrain.py --data data_dk` adds elevation, slope and topographic wetness
   index per location from Copernicus GLO-30. `--source dhm` uses the 0.4 m Danish lidar model
   instead, but needs a Datafordeler account.
3. Labels: `python build_labels.py --data data_dk` (SoilGrids and ERA5 soil moisture from Google's
   ARCO-ERA5 copy, which has no rate limit).
4. Check files: `python check_patches.py --data data_dk --move` moves damaged `.npz` files aside.
   Copying the data between UCloud workspaces damaged 3 of 356,605 files.
5. Search: `python tune.py --data-dir data_dk --split space-time` trains 72 settings, ranks them by
   validation AUC, and scores only the best one on the test set (5 seeds).
6. Compare: `python evaluate.py --data-dir data_dk --split space-time --ablations --hparams outputs/tuning_dk.json`,
   and again with `--split year --test-from 2025-01-01`.
7. Figures: `python make_figures_dk.py . figures` and `python make_exploratory_figures.py . figures`.

## Inputs

| Group | Channels |
| --- | --- |
| Optical | Sentinel-2 NIR, red, green, blue reflectance, and a mask (1 on clear days, 0 when missing) |
| Radar | Sentinel-1 VV and VH in dB, and VV - VH |
| Terrain | elevation, slope, topographic wetness index |

Weather (ERA5) and soil maps (SoilGrids) are not inputs, because the labels are computed from them.
They can only be switched on with `--allow-leaky-inputs`, which I use to measure the leak
(`evaluate.py --leak-demo`).

## Labels

I have no field measurements, so the labels are modelled:

1. Soil: clay, silt, sand, bulk density and organic carbon at 30-60 cm from
   [SoilGrids](https://soilgrids.org), 250 m.
2. Moisture: ERA5 volumetric soil moisture at 28-100 cm, 12:00 UTC on the image date, from
   ARCO-ERA5 (0.25 degrees), interpolated from the nearby land grid points. Coastal points that are
   partly sea are left out. The Funen data used ERA5-Land from Open-Meteo instead
   (`--moisture-source open-meteo`); on Funen the two agree on 85% of labels.
3. Suction and saturation: HYPRES pedotransfer functions and the van Genuchten curve (Wösten et
   al., 1999). I checked the coefficients against two published restatements.
4. Strength: the Terranimo regression in `soil_labels.py` (Schjønning et al., 2023). Suction is
   clamped to the fitted range, 50-300 hPa.
5. Risk: wheel stress divided by soil strength, for a reference tractor wheel (120 kPa). Below 1
   is low risk.
6. Targets: only low risk counts as safe. The second target is the strength itself in kPa.

90% of the Denmark patches are safe (79-81% in December to March, 96-98% in May to September), so
always answering "safe" already gives 90% accuracy. That's why I rank models by ROC AUC.

## Train, validation and test sets

- Test (`--split space-time`, the default): new 20 km blocks and new 14-day date groups, with a
  3-day buffer. Patches that are in only one of the two are dropped, so no test patch shares a place
  or a date with training.
- Validation: taken out of the training part the same way. It picks the best epoch, the safe/unsafe
  threshold (the cut-off that catches 90% of unsafe validation patches) and the hyperparameters.
- Year split (`--split year --test-from 2025-01-01`): train before 2025 (185k patches), test after.

## Results (Denmark, satellite data only)

Search (`outputs/tuning_dk.txt`): validation AUC went from 0.741 to 0.774 over the 72 settings. The
best was the small CNN with lr 1e-3, weight decay 1e-4, optical dropout 0.3 and unsafe weight 2. All
of the top 10 used the small CNN. Weight decay, dropout and the unsafe weight moved the average by
0.003 or less.

Test set for the chosen setting (split seed 42, 5 seeds, 21,412 / 11,651 / 64,432 patches):

| | Accuracy | Tuned threshold: found / flagged | AUC | Strength error |
| --- | --- | --- | --- | --- |
| Tuned model | 89.8 ± 1.1% | 91% / 56% | 0.759 ± 0.008 | 35.7 kPa |
| Month-only guess | 90.5% | - | 0.733 | 42.0 kPa |
| Always "safe" | 90.5% | - | - | - |

Inputs (`outputs/eval_dk_spacetime.txt` over 5 space-time splits, `outputs/eval_dk_year.txt` over 3 seeds):

| Inputs | AUC, space-time | AUC, year split |
| --- | --- | --- |
| All (optical, radar, terrain) | 0.761 ± 0.016 | 0.821 ± 0.003 |
| Radar + terrain | 0.756 ± 0.022 | 0.812 ± 0.006 |
| Optical + terrain | 0.727 ± 0.024 | 0.804 ± 0.011 |
| Optical + radar | 0.661 ± 0.012 | 0.727 ± 0.006 |
| Month-only guess | 0.720 ± 0.012 | 0.789 ± 0.002 |

Compared split by split, terrain adds 0.100 AUC, radar 0.033 and optical 0.005, which is within the
noise. Optical dropout adds 0.003 and ResNet-18 loses 0.008. Two runs of the same setting differ by
0.002 ± 0.006, so that is roughly the noise level. All inputs against the month-only guess:
+0.041 ± 0.016 (year split +0.032 ± 0.005).

In short, terrain carries most of the signal, radar helps a little (mostly on cloudy days), and I
couldn't measure any gain from the optical image. The model is only slightly better than the
calendar. At threshold 0.5 it is less accurate than always saying "safe", and to find 90% of unsafe
patches it has to flag about half of the safe ones. The year split trains on 7 times more data, and
the gap over the month-only guess doesn't grow.

## What went wrong along the way

- My first version leaked. On Funen, gradient boosting on ERA5 weather and SoilGrids got 93.4%
  accuracy (AUC 0.97), against 77.9% (AUC 0.82) for the image model. But the label is a formula of
  the same SoilGrids values and ERA5 moisture, so the model was just learning the formula back. The
  split also held out 5 km blocks but not dates. A check on Funen (2 seeds) showed that holding out
  dates changed AUC by at most 0.024, while with soil inputs it stayed above 0.93, so the input leak
  was the big one.
- Terrain bug: the first Denmark search trained on only 6,293 patches. 38,656 of the 57,122 terrain
  downloads had failed, and the loader dropped those patches without saying so. I fixed the download
  (one tile search, retries) and the loader now warns. With 3.4 times more data the test AUC stayed
  the same (0.762, then 0.759).
- Damaged files: 3 patch files got damaged when I copied the data on UCloud. `check_patches.py`
  finds them, and `evaluate.py` now resumes after a crash.
- The Open-Meteo rate limit stopped the moisture download, so I switched to ARCO-ERA5. I also tried
  correcting ERA5 moisture for soil type. It looked reasonable but dropped agreement with ERA5-Land
  from 85% to 72%, so it is off by default (`--moisture-scaling none`).
- Clustering (k-means and Gaussian mixtures, 2-8 clusters) didn't find the labels. On Funen the
  adjusted Rand index was at most 0.011, and the clusters followed the month instead.

## Limitations

- The labels are modelled, not measured: soil at 250 m, moisture at 0.25 degrees (about 25 km), and
  the strength regression explains only 39% of the variation. None of it is checked in the field.
- Terrain is the 30 m Copernicus model, not the 0.4 m Danish lidar model.
- The space-time split leaves only about 8% of the data for training.
- The search trained each setting once, and the top settings differ by less than the run-to-run
  noise.

## Files

| File | What it does |
| --- | --- |
| `fetch_bulk.py` | Denmark patches: radar on every pass, optical when clear, into `data_dk/`. |
| `fetch_terrain.py` | Elevation, slope and wetness index per location (Copernicus GLO-30 or DHM). |
| `build_labels.py` | Soil and moisture per patch, written to `labels.csv`. |
| `check_patches.py` | Finds damaged `.npz` files and moves them aside. |
| `tune.py` | Hyperparameter search on validation, then one test score for the best setting. |
| `evaluate.py` | Compares inputs and variants over several splits (`--leak-demo` for the leaky setups). |
| `cluster.py` | Unsupervised check: k-means and Gaussian mixtures against the labels. |
| `train.py` / `predict.py` | Training, and prediction for a single location. |
| `app.py` | Local Streamlit demo (`streamlit run app.py`), uses `checkpoints/dk_full.pt`. |
| `dataset.py` | Datasets and the space-time, time, year and spatial splits. |
| `model.py` | Small CNN (or ResNet-18) with a safe/unsafe head and a soil-strength head. |
| `soil_labels.py` | Soil strength and tractor risk formulas. |
| `fetch_sentinel.py`, `fetch_radar.py`, `fetch_weather.py`, `tabular_baseline.py` | The Funen version. |
| `make_figures_dk.py` | The result figures in `figures/` (AUC by input, ROC curves). |
| `make_exploratory_figures.py` | The other report figures: study area, monthly unsafe share, an example patch, the search, predicted probabilities. Needs `data_dk/`. |
| `ucloud/` | Setup and the two job scripts. |

## Results included in the repository

The data folders aren't included (about 12 GB); the scripts above rebuild them. What is included:

- `outputs/tuning_dk.*`, `outputs/eval_dk_spacetime.*`, `outputs/eval_dk_year.*`: the search and
  evaluation results, as `.txt` tables and `.json` with per-run metrics and predictions. In these
  files the strength error is on the internal 0-100 scale (strength / 250 kPa x 100), so multiply
  by 2.5 to get kPa.
- `outputs/clusters_dk.txt`: clustering on the Denmark data.
- `checkpoints/dk_full.pt`: the demo model used by `app.py` and `predict.py`.
- `figures/`: the seven figures in the report.
