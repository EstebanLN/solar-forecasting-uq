# Results Summary (obsolete)

> **Obsolete: do not use or cite.** Made with satellite images that did not contain the stations, or with samples and code
> later found wrong. Kept only as a record; `src/solar_uq/known_defects.py` says what is wrong with each family.

Test set, mean ± std over seeds {1, 7, 42}; per seed, the run with the lowest validation RMSE_day. Persistence and the networks are scored on every 10-min test sample; SARIMA (causal rolling origin) only on on-the-hour origins, so its row is not on the same sample. The same-sample comparison and the paired tests are in runs/paired_comparison/summary.json (scripts/analysis/paired_comparison.py).


## ELPASO


### 1 h

| Model | RMSE_day (W/m²) | Skill_day | Seeds |
|---|---|---|---|
| Persistence | 206.0 | 0.000 | — |
| SARIMA | 123.6 | 0.395 | — |
| MLP (Optuna) | 166.7 ±4.3 | 0.191 ±0.021 | 3/3 ✓ |
| ResNet+LSTM (Optuna v2) | 143.1 ±2.1 | 0.305 ±0.010 | 3/3 ✓ |
| GraphSAGE+LSTM (Optuna v2) | 148.0 ±5.1 | 0.281 ±0.025 | 3/3 ✓ |
| Surface-only LSTM (Optuna) | 118.7 ±1.5 | 0.424 ±0.007 | 3/3 ✓ |
| Fusion ResNet+LSTM | 117.6 ±2.1 | 0.429 ±0.010 | 3/3 ✓ |
| Fusion GraphSAGE+LSTM | 115.9 ±0.6 | 0.437 ±0.003 | 3/3 ✓ |

### 3 h

| Model | RMSE_day (W/m²) | Skill_day | Seeds |
|---|---|---|---|
| Persistence | 412.4 | 0.000 | — |
| SARIMA | 132.2 | 0.680 | — |
| MLP (Optuna) | 218.9 ±4.7 | 0.469 ±0.011 | 3/3 ✓ |
| ResNet+LSTM (Optuna v2) | 175.8 ±8.0 | 0.574 ±0.019 | 3/3 ✓ |
| GraphSAGE+LSTM (Optuna v2) | 169.3 ±2.8 | 0.589 ±0.007 | 3/3 ✓ |
| ConvGraph+LSTM | 172.4 ±11.4 | 0.582 ±0.028 | 3/3 ✓ |
| Surface-only LSTM (Optuna) | 139.7 ±8.0 | 0.661 ±0.019 | 3/3 ✓ |
| Fusion ResNet+LSTM | 132.5 ±1.5 | 0.679 ±0.004 | 3/3 ✓ |
| Fusion GraphSAGE+LSTM | 133.1 ±3.8 | 0.677 ±0.009 | 3/3 ✓ |

### 6 h

| Model | RMSE_day (W/m²) | Skill_day | Seeds |
|---|---|---|---|
| Persistence | 566.4 | 0.000 | — |
| SARIMA | 131.2 | 0.768 | — |
| MLP (Optuna) | 274.2 ±7.7 | 0.516 ±0.014 | 3/3 ✓ |
| ResNet+LSTM (Optuna v2) | 241.0 ±19.8 | 0.575 ±0.035 | 3/3 ✓ |
| GraphSAGE+LSTM (Optuna v2) | 236.4 ±21.6 | 0.583 ±0.038 | 3/3 ✓ |
| ConvGraph+LSTM | 215.6 ±1.0 | 0.619 ±0.002 | 3/3 ✓ |
| Surface-only LSTM (Optuna) | 141.5 ±3.0 | 0.750 ±0.005 | 3/3 ✓ |
| Fusion ResNet+LSTM | 147.9 ±7.6 | 0.739 ±0.013 | 3/3 ✓ |
| Fusion GraphSAGE+LSTM | 143.0 ±4.2 | 0.748 ±0.007 | 3/3 ✓ |
| ResNet+LSTM (SGLD) † | 385.8 | 0.319 | — |

## UNIANDES


### 1 h

| Model | RMSE_day (W/m²) | Skill_day | Seeds |
|---|---|---|---|
| Persistence | 293.9 | 0.000 | — |
| SARIMA | 227.2 | 0.225 | — |
| ResNet+LSTM (baseline, pre-Optuna) | 251.8 ±3.4 | 0.143 ±0.012 | 3/3 ✓ |
| GraphSAGE+LSTM (baseline, pre-Optuna) | 248.9 ±8.2 | 0.153 ±0.028 | 3/3 ✓ |
| MLP (Optuna) | 266.9 ±11.8 | 0.092 ±0.040 | 3/3 ✓ |
| ResNet+LSTM (Optuna v2) | 246.8 ±3.9 | 0.160 ±0.013 | 3/3 ✓ |
| GraphSAGE+LSTM (Optuna v2) | 246.7 ±3.8 | 0.160 ±0.013 | 3/3 ✓ |
| Surface-only LSTM (Optuna) | 216.7 ±1.5 | 0.263 ±0.005 | 3/3 ✓ |
| Fusion ResNet+LSTM | 213.9 ±0.5 | 0.272 ±0.002 | 3/3 ✓ |
| Fusion GraphSAGE+LSTM | 214.4 ±0.8 | 0.270 ±0.003 | 3/3 ✓ |
| ResNet+LSTM (SGLD) † | 271.8 | 0.075 | — |
| ResNet+LSTM (v1, record only) | 245.2 ±3.6 | 0.166 ±0.012 | 3/3 ✓ |
| GraphSAGE+LSTM (v1, record only) | 248.6 ±3.3 | 0.154 ±0.011 | 3/3 ✓ |

### 3 h

| Model | RMSE_day (W/m²) | Skill_day | Seeds |
|---|---|---|---|
| Persistence | 405.0 | 0.000 | — |
| SARIMA | 238.4 | 0.418 | — |
| ResNet+LSTM (baseline, pre-Optuna) | 256.5 ±4.4 | 0.367 ±0.011 | 3/3 ✓ |
| GraphSAGE+LSTM (baseline, pre-Optuna) | 253.8 ±3.5 | 0.373 ±0.009 | 3/3 ✓ |
| MLP (Optuna) | 277.5 ±4.7 | 0.315 ±0.012 | 3/3 ✓ |
| ResNet+LSTM (Optuna v2) | 258.9 ±6.7 | 0.361 ±0.017 | 3/3 ✓ |
| GraphSAGE+LSTM (Optuna v2) | 257.3 ±5.5 | 0.365 ±0.013 | 3/3 ✓ |
| ConvGraph+LSTM | 259.6 | 0.359 | 1/3 |
| Surface-only LSTM (Optuna) | 243.6 ±5.6 | 0.399 ±0.014 | 3/3 ✓ |
| Fusion ResNet+LSTM | 228.1 ±1.8 | 0.437 ±0.004 | 3/3 ✓ |
| Fusion GraphSAGE+LSTM | 231.3 ±2.5 | 0.429 ±0.006 | 3/3 ✓ |
| ResNet+LSTM (v1, record only) | 258.0 ±2.0 | 0.363 ±0.005 | 3/3 ✓ |
| GraphSAGE+LSTM (v1, record only) | 252.3 ±1.7 | 0.377 ±0.004 | 3/3 ✓ |

### 6 h

| Model | RMSE_day (W/m²) | Skill_day | Seeds |
|---|---|---|---|
| Persistence | 470.9 | 0.000 | — |
| SARIMA | 238.7 | 0.492 | — |
| ResNet+LSTM (baseline, pre-Optuna) | 294.1 ±19.2 | 0.370 ±0.050 | 3/3 ✓ |
| GraphSAGE+LSTM (baseline, pre-Optuna) | 273.1 ±6.9 | 0.420 ±0.015 | 3/3 ✓ |
| MLP (Optuna) | 283.5 ±1.2 | 0.398 ±0.003 | 3/3 ✓ |
| ResNet+LSTM (Optuna v2) | 284.5 ±5.5 | 0.396 ±0.012 | 3/3 ✓ |
| GraphSAGE+LSTM (Optuna v2) | 274.5 ±6.2 | 0.417 ±0.013 | 3/3 ✓ |
| ConvGraph+LSTM | 293.4 ±9.3 | 0.377 ±0.020 | 3/3 ✓ |
| Surface-only LSTM (Optuna) | 239.8 ±7.9 | 0.491 ±0.017 | 3/3 ✓ |
| Fusion ResNet+LSTM | 236.7 ±8.6 | 0.497 ±0.018 | 3/3 ✓ |
| Fusion GraphSAGE+LSTM | 232.8 ±0.6 | 0.506 ±0.001 | 3/3 ✓ |
| ResNet+LSTM (SGLD) † | 854.1 | -0.814 | — |
| ResNet+LSTM (v1, record only) | 296.9 ±10.5 | 0.370 ±0.022 | 3/3 ✓ |
| GraphSAGE+LSTM (v1, record only) | 273.2 ±3.6 | 0.420 ±0.008 | 3/3 ✓ |

† Record only, not a result: produced before a bug was fixed.
SGLD_SCALE: the likelihood was a mean-reduced MSE, under-weighted by n/(2 sigma^2) (~3e4), so the chain sampled close to the prior (fixed in b604192).
