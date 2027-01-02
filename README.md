# Short-Term Solar Irradiance Forecasting at Contrasting Colombian Sites

Forecasts of global horizontal irradiance (GHI) 1, 3 and 6 hours ahead at two climatically contrasting
Colombian sites, from GOES-16 satellite images and ground-station measurements, with their epistemic
and aleatoric uncertainty.

Every network goes through the same tuning protocol and is scored on the same test samples:

| Input | Networks |
|-------|----------|
| Satellite | FlatMLP, ResNet-LSTM, GraphSAGE-LSTM (tuned and fixed graph), ConvGraph-LSTM (central patch by convolution, neighbouring tiles as graph nodes) |
| Satellite and surface | Fusion ResNet-LSTM, Fusion GraphSAGE-LSTM |
| Surface | Surface-only LSTM, the ablation that tells what the satellite adds; surface-only MLP, FlatMLP on the surface record |

The surface record includes the hour and the day of year. The networks that read only images are not given either.

They are measured against persistence, climatology-persistence (CLIPER) and a causal SARIMA, and their
bands against a persistence ensemble and dressed CLIPER. Epistemic uncertainty is estimated with deep
ensembles, SWAG and MultiSWAG, Monte Carlo dropout and multi-chain SGLD; aleatoric uncertainty with a
variance network trained on a Gamma likelihood.

The repository accompanies two manuscripts in preparation; see [`CITATION.cff`](CITATION.cff).

> **Status (December 2026).** The satellite archive used until 2026-12-28 did not contain the stations.
> The images have been downloaded again from NOAA and every network is being trained again, so there are
> no results to report yet. Earlier runs are kept in `runs/_data_v1/` and `results/_data_v1/` only as a
> record; [`known_defects.py`](src/solar_uq/known_defects.py) lists what is wrong with each of them, and
> the code that made them is at commit `df75694`.

## Study sites

| Site | Coordinates | Elevation | Climate | Ground record |
|------|-------------|-----------|---------|---------------|
| **El Paso** (Cesar) | 9.784° N, 73.723° W | ~50 m | High-irradiance Caribbean lowland | Mar 2022 – Mar 2024 |
| **Uniandes** (Bogotá) | 4.602° N, 74.066° W | ~2600 m | Equatorial Andean mountain | Sep 2023 – Mar 2025 |

## Repository structure

```
src/solar_uq/        Package: data, models, training, uncertainty, metrics
  paths.py             where data, runs and results live
  zoo.py               builds any network and its data by name
  cli.py               the options that name a cell, shared by the scripts
  run_select.py        which run of a cell is the canonical one
  known_defects.py     runs made with code or data later found wrong
scripts/             Entry points, in pipeline order; all accept --help
  data/                download, check and prepare the images and the samples
  baselines/           reference forecasts, SARIMA
  tuning/              search and retraining of one cell
  uq/                  variance network, ensembles, SWAG, MC dropout, lottery tickets, SGLD
  analysis/            audit, tables, tests and figures
  run_grid.py          runs everything that is missing, in order, on one machine
notebooks/           Alignment of the ground records
tests/               Unit tests
docker/              Frozen environment of the experiments
runs/                One directory per run with its summary.json; weights are not in git
results/             Tables and figures built from runs/
data/                Not in git
```

## Setup

```bash
git clone https://github.com/EstebanLN/solar-forecasting-uq.git
cd solar-forecasting-uq
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # the build for your CUDA version
pip install -e ".[dev]"
python -m pytest -q tests/
```

The exact environment of the experiments is frozen in
[`docker/requirements.lock.txt`](docker/requirements.lock.txt), the same on every machine that ran them, and
reproduced by the image in [`docker/`](docker/).

## Data

- **GOES-16 ABI L2 MCMIPF**: public, NOAA Open Data Dissemination (`s3://noaa-goes16`). The scripts read
  only the part around the stations, at the original resolution (2 km, 10 minutes, 16 bands).
- **Ground stations**: available from the corresponding author upon reasonable request. The CSV files go in `data/raw/ground/`.

## Reproducing the experiments

**1. Data.** `check_goes.py` confirms that the images contain the stations and carry the right time by
comparing them with the measured irradiance; `build_manifests.py` refuses to run without its approval.

```bash
jupyter nbconvert --to notebook --execute notebooks/01_ground_eda.ipynb --output-dir /tmp
python scripts/data/download_goes.py --keep sites      # windows around each station
python scripts/data/download_goes.py --keep region     # whole region, only for ConvGraph
python scripts/data/check_goes.py
python scripts/data/build_patch_store.py
python scripts/data/build_manifests.py
python scripts/data/build_neighbor_pool.py             # only for ConvGraph
```

**2. References.**

```bash
python scripts/baselines/reference.py
python scripts/baselines/reference_sensitivity.py      # what a bias of the clear-sky model would change
python scripts/baselines/reference_by_month.py         # are the test months like the rest of the record?
python scripts/baselines/sarima_order_search.py        # six candidate orders, by AIC on the training split
python scripts/baselines/sarima.py --site elpaso       # picks one by validation RMSE_day and forecasts the test; also --site uniandes
```

**3. Networks and uncertainty.** `run_grid.py` reads from `runs/` what is done and launches the rest, so a
stopped grid continues by running the same command.

```bash
python scripts/run_grid.py --rehearse                  # every stage on a few samples, in runs/_rehearsal/
python scripts/run_grid.py --status                    # what is done and what is left
python scripts/run_grid.py                             # everything except SGLD
python scripts/run_grid.py --stages sgld --archs mlp --arms lora_r8
```

One cell can also be run on its own:

```bash
python scripts/tuning/tune.py --arch fusion_resnet --site elpaso --hours_ahead 6 --seed 42
python scripts/uq/variance_net.py --arch fusion_resnet --site elpaso --hours_ahead 6 --seed 42
```

Negative control of an image-only network, trained with the images of another day:

```bash
python scripts/analysis/image_control.py --arch resnet --site elpaso --hours_ahead 1 --seed 42
```

The two estimators whose correct answer is known in closed form or by construction are checked against it, and
the step of plain SGLD is screened before its chains run:

```bash
python scripts/uq/sgld_naive_validation.py       # SGLD and pSGLD on a Bayesian linear regression
python scripts/uq/variance_net_validation.py     # variance network on a known sigma(x)
python scripts/uq/sgld_step_screen.py --arch mlp --site elpaso --hours_ahead 6 --seed 42
```

**4. Tables and figures.**

```bash
python scripts/analysis/audit_runs.py            # consistency of the runs; the results table requires it
python scripts/analysis/results_table.py         # results/summary.{md,csv}, results/master.csv, results/clock.csv
python scripts/analysis/paired_comparison.py     # paired block bootstrap
python scripts/analysis/predictive_bands.py      # scores of every predictive band
python scripts/analysis/ensemble_size.py         # would more members make a better epistemic term? (uq/ensemble_members.py)
python scripts/analysis/paper_figures.py
python scripts/analysis/satellite_figures.py
python scripts/analysis/cloud_reach.py           # how far from the station the images hold information
python scripts/analysis/erratic_days.py          # what the rule for erratic days changes in the test scores
python scripts/analysis/pruning.py               # test error against the share of weights kept
python scripts/analysis/uq_figures.py            # reliability of the bands, and their error by width
```

## Citation

Please cite the repository through [`CITATION.cff`](CITATION.cff) until the articles are published.

## License

To be specified upon publication.
