"""The SWAG samples have the covariance of equation 1 of Maddox et al. (2019)."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from solar_uq import paths
from solar_uq.intervals import band_crps
from solar_uq.run_select import swag_step_file
from solar_uq.swag import LRS, SWAG

spec = importlib.util.spec_from_file_location("swag_script", Path(__file__).resolve().parents[1] / "scripts" / "uq" / "swag.py")
swag_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(swag_script)


def test_samples_follow_equation_1_of_maddox():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1, bias=False)
    swag = SWAG(model, rank=5)
    for w in torch.randn(8, 3) * torch.tensor([1.0, 0.1, 3.0]):
        model.weight.data.copy_(w[None])
        swag.collect()

    D = torch.stack(swag.dev, dim=1).double()
    diag = torch.diag(swag.sq_mean - swag.mean ** 2)
    expected = 0.5 * (diag + D @ D.T / (D.shape[1] - 1))

    g = torch.Generator().manual_seed(1)
    draws = []
    for _ in range(20000):
        swag.sample(generator=g)
        draws.append(model.weight.detach().flatten().clone())
    draws = torch.stack(draws).double()

    sd = expected.diagonal().sqrt()
    assert torch.allclose(torch.cov(draws.T) / torch.outer(sd, sd), expected / torch.outer(sd, sd), atol=0.04)
    assert torch.allclose((draws.mean(0) - swag.mean) / sd, torch.zeros(3, dtype=torch.float64), atol=0.04)


def test_the_step_is_chosen_with_the_band_that_is_reported(tmp_path, monkeypatch):
    """A band as wide as the noise wins on its own and loses once sigma_a is added to it."""
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    y = 500 + 100 * np.random.default_rng(0).standard_normal(20000)
    sigma_epi = {lr: 100.0 if lr == LRS[-1] else 10.0 + i for i, lr in enumerate(LRS)}

    def runs(arch, site, hours, seed, lr):
        d = tmp_path / f"{site}_{lr:g}"
        d.mkdir(exist_ok=True)
        band = dict(y=y, mu=np.full(len(y), 500.0), sigma_epi=np.full(len(y), sigma_epi[lr]))
        np.savez(d / "val_pred.npz", **band)
        return [dict(run_dir=d, final_val=dict(crps_day=float(band_crps(y, band["mu"], band["sigma_epi"]).mean())))]

    monkeypatch.setattr(swag_script, "swag_runs", runs)
    monkeypatch.setattr(swag_script, "validation_sigma_a", lambda args, site: (y, np.full(len(y), 100.0), f"{site}_variance"))
    swag_step_file("mlp", 6).parent.mkdir()
    swag_script.select(argparse.Namespace(arch="mlp", hours_ahead=6, day_threshold=20.0))
    chosen = json.loads(swag_step_file("mlp", 6).read_text())
    alone = {lr: np.mean(list(c.values())) for lr, c in chosen["val_crps_day_epistemic"].items()}
    assert min(alone, key=alone.get) == f"{LRS[-1]:g}" and chosen["swa_lr"] == LRS[0]
    assert chosen["variance_runs"] == dict(elpaso="elpaso_variance", uniandes="uniandes_variance")
