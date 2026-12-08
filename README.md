# Short-Term Solar Irradiance Forecasting at Contrasting Colombian Sites

Short-term Global Horizontal Irradiance (GHI) forecasting at horizons of 1, 3, and
6 hours, from GOES-16 geostationary satellite imagery and ground-station
measurements, benchmarked at two climatically contrasting Colombian sites.

The project compares graph-based and convolutional spatio-temporal deep learning —
**GraphSAGE-LSTM**, which treats each satellite patch as a graph of pixels (with a
fixed vs. tuned distance-weighted graph-construction ablation), and **ResNet-LSTM** —
against a **FlatMLP** spatial-ablation baseline, **SARIMA**, and **persistence**. A
**multisource residual-fusion** variant augments the satellite encoder with co-located
surface features, and a satellite-only **ConvGraph-LSTM** hybrid encodes the central
patch convolutionally while representing randomly-sampled neighbouring patches as
GraphSAGE nodes, probing the value of wider spatial context. A **surface-only LSTM**
trained on the ground variables alone attributes how much of the fusion skill comes
from the satellite.

Predictive uncertainty is decomposed into an epistemic share (a **deep ensemble**) and
an aleatoric share (a **Gamma-likelihood variance network**). **SGLD posterior
sampling**, the estimator originally planned, is reported as a negative result: the
implementation recovers a closed-form posterior (split-R-hat 1.008) but four chains do
not mix on these networks (R-hat about 1.2, bulk-ESS about 8).

This repository accompanies the manuscript *"Short-Term Solar Irradiance Forecasting
at Contrasting Colombian Sites: Graph and Convolutional Deep Learning with Multisource
Fusion and SGLD Epistemic Uncertainty"* (Ladino Nieto & Villarraga Florez, in
preparation). See [`CITATION.cff`](CITATION.cff).

---

## Study sites

| Site | Coordinates | Elevation | Climate | Data period |
|------|-------------|-----------|---------|-------------|
| **El Paso** (César, Colombia) | 9.737° N, 73.695° W | ~50 m | High-irradiance Caribbean lowland | Mar 2022 – Mar 2024 |
| **Uniandes** (Bogotá, Colombia) | 4.602° N, 74.066° W | ~2 600 m | Equatorial Andean mountain | Sep 2023 – Mar 2025 |

---

## Repository structure

```
.
├── configs/              # Experiment configuration (paths, splits, patch size)
├── data/                 # All data, not in git
│   ├── raw/ground/       #   ground-station CSVs as received
│   ├── goes16_mcmipf/    #   GOES-16 MCMIPF patches (.npz by year/month)
│   ├── ground_aligned/   #   cleaned 10-min UTC ground series (.parquet)
│   ├── metadata/         #   site centre pixels on the GOES grid
│   ├── neighbor_pool_v1/ #   256 candidate neighbour patches per site
│   ├── patches_v1/       #   satellite patches extracted per site
│   └── datasets/         #   manifests and graphs fed to the models
├── docker/               # Reproducible image (Dockerfile, compose)
├── notebooks/            # Data preparation and exploration (EDA, georeferencing, manifests)
├── results/              # Aggregated metrics (summary.md/.csv, master.csv) and figures
├── runs/                 # One directory per run (summary.json) and paired_comparison/; checkpoints not in git
├── scripts/              # Entrypoints, one folder per pipeline stage
│   ├── data/             #   derive_surface_features, build_manifests, build_patch_store,
│   │                     #   build_neighbor_pool, convert_pool_to_npy
│   ├── baselines/        #   sarima (causal rolling-origin), sarima_order_search
│   ├── training/         #   train_resnet_lstm, train_graphsage_lstm (fixed-config baselines)
│   ├── tuning/           #   tune_<model> (Optuna) and refit_draws (re-train the best config)
│   ├── uq/               #   sgld, sgld_multichain, deep_ensemble, mc_dropout, swag,
│   │                     #   variance_net, combined_uq, lottery_ticket, run_sgld_protocol.sh
│   ├── analysis/         #   audit_runs, results_table, paired_comparison, figures
│   └── check_gpu.py
├── src/solar_uq/         # Core package: datasets, models, training, metrics, UQ, zoo
├── tests/                # Unit tests
├── pyproject.toml        # Package build config (pip install -e .)
└── requirements.txt      # Pinned dependencies
```

---

## Setup

```bash
git clone <repo-url>
cd Proyecto_e_ladino

python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt   # pins a CUDA 13 PyTorch build
pip install -e .                   # installs the solar_uq package
```

> **PyTorch note:** `requirements.txt` pins a CUDA 13 build. For a different CUDA
> version, install the matching wheel from [pytorch.org](https://pytorch.org)
> before running `pip install -r requirements.txt`.

Verify CUDA availability:
```bash
.venv/bin/python scripts/check_gpu.py
```

---

## Reproducing an experiment

**Data preparation** (raw data are not in git; place the station CSVs in
`data/raw/ground/` and the GOES-16 MCMIPF hourly files in `data/goes16_mcmipf/`):

```bash
# 1. raw CSV -> cleaned 10-min UTC series in data/ground_aligned/ (run all cells)
jupyter nbconvert --to notebook --execute notebooks/01_ground_eda.ipynb --output-dir /tmp
# 2. Uniandes: derived surface features (El Paso's CSV already has them)
.venv/bin/python scripts/data/derive_surface_features.py
# 3. train/val/test manifests per site and horizon
.venv/bin/python scripts/data/build_manifests.py
# 4. per-site satellite crops; ConvGraph also needs the neighbour pool
.venv/bin/python scripts/data/build_patch_store.py
.venv/bin/python scripts/data/build_neighbor_pool.py --site uniandes   # and --site elpaso
.venv/bin/python scripts/data/convert_pool_to_npy.py
```

`scripts/` is ordered by pipeline stage: `data/` → `baselines/` → `tuning/` →
`uq/` → `analysis/`. Each `tuning/tune_<model>.py` runs an Optuna hyperparameter
search for one `(site, horizon, seed)` combination and writes a run directory under
`runs/`. Every entrypoint accepts `--help`.

```bash
# GraphSAGE-LSTM at Uniandes, 1-hour horizon, seed 42
.venv/bin/python scripts/tuning/tune_graphsage_lstm.py \
  --site uniandes --hours_ahead 1 --seed 42 \
  --n_trials 75 --runs_root runs/graphsage_lstm_optuna_v2

# Multisource fusion variant (satellite + surface features)
.venv/bin/python scripts/tuning/tune_resnet_lstm.py --fusion \
  --site elpaso --hours_ahead 6 --seed 42 \
  --n_trials 75 --runs_root runs/fusion_resnet_lstm

# ConvGraph-LSTM (satellite-only conv + graph-over-neighbours hybrid)
.venv/bin/python scripts/tuning/tune_convgraph_lstm.py \
  --site elpaso --hours_ahead 6 --seed 42 --n_trials 25 --num_workers 4

# Uncertainty: deep ensemble + per-member variance network, then the combined band
.venv/bin/python scripts/uq/variance_net.py --arch resnet --site uniandes --hours_ahead 1 --seed 42 --optuna_version v2
.venv/bin/python scripts/uq/combined_uq.py --arch resnet --site uniandes --hours_ahead 1 --optuna_version v2
```

Aggregate all completed runs, compare models on the same test sample, and run the tests:
```bash
.venv/bin/python scripts/analysis/audit_runs.py         # checks runs before any table is built
.venv/bin/python scripts/analysis/results_table.py      # → results/summary.{md,csv}
.venv/bin/python scripts/analysis/paired_comparison.py --help   # block-bootstrap paired test
.venv/bin/python -m pytest -q tests/
```

---

## Key results (test set, skill vs. persistence)

> **Status, 2026-11-10:** the table below predates the completion of the four-seed
> ResNet-LSTM grid and the multi-draw retraining protocol and is being regenerated;
> treat it as superseded. In particular a surface-only LSTM reaches 0.756 at El Paso
> 6 h, above every satellite-only model.

| Model | Site | Horizon | skill_day |
|-------|------|---------|-----------|
| **Fusion ResNet-LSTM** (satellite + surface) | El Paso | 6 h | **0.739 ± 0.019** |
| **ConvGraph-LSTM** (satellite-only hybrid) | El Paso | 6 h | 0.620 ± 0.001 |
| GraphSAGE-LSTM (tuned k-NN) | El Paso | 6 h | 0.604 ± 0.007 |
| ResNet-LSTM | El Paso | 6 h | 0.588 ± 0.030 |
| GraphSAGE-LSTM (fixed graph) | Uniandes | 6 h | 0.417 ± 0.008 |
| ResNet-LSTM | Uniandes | 1 h | 0.161 ± 0.014 |

Graph-based encoders are competitive with or better than convolutional ones at
multi-hour horizons; absolute skill is markedly lower at the high-altitude mountain
site. Adding surface features (multisource fusion) improves skill over the
satellite-only encoders at every site and horizon, and the satellite-only
ConvGraph-LSTM hybrid gives the highest satellite-only skill at El Paso but no
gain at Uniandes — the value of wider spatial context is itself site-dependent.
Full table: [`results/summary.md`](results/summary.md).

> `src/solar_uq/conformal.py` (split conformal prediction) is exploratory and outside
> the manuscript scope.

---

## Citation

If you use this code, please cite the repository via [`CITATION.cff`](CITATION.cff).
Once the manuscript is published this will be updated to the article reference:

```bibtex
@article{ladino2026solar,
  title   = {Short-Term Solar Irradiance Forecasting at Contrasting Colombian Sites:
             Graph and Convolutional Deep Learning with Multisource Fusion and SGLD
             Epistemic Uncertainty},
  author  = {Ladino Nieto, Esteban and Villarraga Florez, Daniel Francisco},
  journal = {(in preparation)},
  year    = {2026}
}
```

---

## License

To be specified upon publication.
