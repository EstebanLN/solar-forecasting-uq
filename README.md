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
not mix on these networks (dense ResNet-LSTM: R-hat up to 1.31, effective sample size
about 8). Runs made before a bug was fixed stay in `runs/` as a record and are listed in
[`known_defects.py`](src/solar_uq/known_defects.py).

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
│   │                     #   variance_net, combined_uq, lottery_ticket, run_sgld_protocol.sh,
│   │                     #   run_lottery_grid.sh, run_swag_grid.sh
│   ├── analysis/         #   audit_runs, results_table, paired_comparison, figures
│   └── check_gpu.py
├── src/solar_uq/         # Core package: datasets, models, training, metrics, UQ, zoo;
│                         #   paths.py is the single definition of the on-disk layout
├── tests/                # Unit tests
└── pyproject.toml        # Package and dependencies (pip install -e .)
```

---

## Setup

```bash
git clone https://github.com/EstebanLN/solar-forecasting-uq.git
cd solar-forecasting-uq

python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu130   # pick your CUDA build
pip install -e ".[dev]"            # solar_uq package and its dependencies (pyproject.toml)
```

> **PyTorch note:** install the PyTorch wheel that matches your CUDA version from
> [pytorch.org](https://pytorch.org) before `pip install -e .`; otherwise pip pulls the
> default build. The exact environment of the reported runs (a CUDA 13 PyTorch
> nightly) is frozen in [`docker/requirements.lock.txt`](docker/requirements.lock.txt)
> and reproduced by the Docker image in [`docker/`](docker/).

Verify CUDA availability:
```bash
.venv/bin/python scripts/check_gpu.py
```

---

## Data availability

- **GOES-16 ABI L2 MCMIPF** imagery is public (NOAA Open Data Dissemination, `s3://noaa-goes16`).
- **Ground-station measurements** (El Paso and Uniandes): *availability and access terms to be defined.*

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
.venv/bin/python scripts/uq/variance_net.py --arch resnet --site uniandes --hours_ahead 1 --seed 42
.venv/bin/python scripts/uq/combined_uq.py --arch resnet --site uniandes --hours_ahead 1

# Uncertainty grids: one protocol for every architecture, site, horizon and seed {1,7,42};
# several workers on one machine share the cells (argument 1 = worker id)
bash scripts/uq/run_lottery_grid.sh 1 "mlp resnet graphsage convgraph fusion_resnet fusion_graphsage"
bash scripts/uq/run_swag_grid.sh 1 "mlp resnet graphsage convgraph fusion_resnet fusion_graphsage"
bash scripts/uq/run_variance_grid.sh 1 "mlp resnet graphsage convgraph fusion_resnet fusion_graphsage"
INPUT_STD=1 LORA_RANK=8 CHAIN_DATA_ORDER=1 bash scripts/uq/run_sgld_protocol.sh mlp uniandes 6 42 0
.venv/bin/python scripts/uq/swag.py --arch mlp --site uniandes --hours_ahead 6 --multi --swa_lr <selected>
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

Daytime skill at 6 h, mean ± std over seeds {1, 7, 42}
(`solar_uq.run_select.REPORT_SEEDS`). SARIMA is scored on on-the-hour origins only.

| Model | El Paso 6 h | Uniandes 6 h |
|-------|-------------|--------------|
| SARIMA (causal rolling origin) | 0.768 | 0.492 |
| Surface-only LSTM | 0.750 ± 0.005 | 0.491 ± 0.017 |
| Fusion GraphSAGE-LSTM (satellite + surface) | 0.748 ± 0.007 | 0.506 ± 0.001 |
| Fusion ResNet-LSTM (satellite + surface) | 0.739 ± 0.013 | 0.497 ± 0.018 |
| ConvGraph-LSTM (satellite only) | 0.619 ± 0.002 | 0.377 ± 0.020 |
| GraphSAGE-LSTM (satellite only) | 0.583 ± 0.038 | 0.420 ± 0.008 |
| ResNet-LSTM (satellite only) | 0.575 ± 0.035 | 0.370 ± 0.022 |

Most of the skill comes from the surface measurements: a paired block-bootstrap
test finds the satellite adding a small robust gain over the surface-only model
only at short horizons (`runs/paired_comparison/`). Among satellite-only models,
GraphSAGE and ResNet are indistinguishable at El Paso 3 h and 6 h, GraphSAGE leads at
Uniandes 6 h, and ConvGraph helps only at El Paso. Absolute skill is markedly lower
at the mountain site. Full tables for every horizon:
[`results/summary.md`](results/summary.md).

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
