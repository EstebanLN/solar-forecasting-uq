import numpy as np
import torch

from solar_uq.sgld import SGLD


def _sample(precond, lr, steps=40000, burn=8000):
    h = torch.tensor([1.0, 100.0], dtype=torch.float64)
    torch.manual_seed(0)
    theta = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = SGLD([theta], lr=lr, precond=precond, precond_freeze=burn if precond else None)
    draws = []
    for t in range(steps):
        opt.zero_grad()
        (0.5 * (h * theta ** 2).sum()).backward()
        opt.step()
        if t >= burn:
            draws.append(theta.detach().numpy().copy())
    return np.array(draws).std(0) * h.sqrt().numpy()


def test_psgld_samples_a_badly_scaled_gaussian():
    np.testing.assert_allclose(_sample(precond=True, lr=0.01), 1.0, rtol=0.1)


def test_plain_sgld_step_is_unchanged():
    torch.manual_seed(1)
    theta = torch.randn(5, dtype=torch.float64, requires_grad=True)
    start = theta.detach().clone()
    opt = SGLD([theta], lr=1e-3, weight_decay=0.5)
    (theta ** 2).sum().backward()
    grad = theta.grad.detach().clone()
    state = torch.get_rng_state()
    opt.step()
    torch.set_rng_state(state)
    expected = start - 1e-3 * (grad + 0.5 * start) + (2e-3) ** 0.5 * torch.randn_like(start)
    torch.testing.assert_close(theta.detach(), expected)


def test_step_decays_to_lr_final_then_holds():
    theta = torch.zeros(3, requires_grad=True)
    opt = SGLD([theta], lr=1e-3, lr_final=2e-4, total_steps=50)
    steps = []
    for _ in range(120):
        opt.zero_grad()
        (theta ** 2).sum().backward()
        steps.append(opt._lr_at(opt.param_groups[0]))
        opt.step()
    assert steps[0] == 1e-3
    assert all(a >= b for a, b in zip(steps[:51], steps[1:51]))
    assert np.allclose(steps[50:], 2e-4)


def test_chain_state_round_trip(tmp_path):
    import importlib.util, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "sgld_multichain", Path(__file__).resolve().parents[1] / "scripts" / "uq" / "sgld_multichain.py")
    mc = importlib.util.module_from_spec(spec)
    sys.modules["sgld_multichain"] = mc
    spec.loader.exec_module(mc)

    def make():
        torch.manual_seed(0)
        m = torch.nn.Linear(3, 1)
        return m, SGLD(m.parameters(), lr=1e-3, lr_final=2e-4, total_steps=20, precond=True, precond_freeze=10)

    model, opt = make()
    for _ in range(15):
        opt.zero_grad()
        model(torch.ones(4, 3)).pow(2).mean().backward()
        opt.step()
    mon = np.arange(12.0).reshape(6, 2)
    path = tmp_path / "chain_0_state.pt"
    mc._save_chain_state(path, 3, model, opt, mon, [(0, 1.5), (2, 2.5)], 9.0)

    model2, opt2 = make()
    st = torch.load(path, weights_only=True)
    model2.load_state_dict(st["model"])
    opt2.load_state_dict(st["opt"])
    opt2._t = int(st["t"])
    assert opt2._t == 15 and int(st["epoch"]) == 3
    for p, q in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p, q)
        assert torch.equal(opt.state[p]["v"], opt2.state[q]["v"])
    assert np.array_equal(st["mon_preds"].numpy(), mon[:3])
    assert st["val_vals"].tolist() == [1.5, 2.5]


# --- The two sampling loops, not just the optimizer ---------------------------------------
# A closed-form check of SGLD alone passed while both loops handed it a mean-reduced MSE, i.e. a
# likelihood under-weighted by n/(2 sigma^2). These run the loops on a Bayesian linear
# regression whose posterior is known.

N, PRIOR = 200, 10.0


class _Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2))

    def forward(self, x):
        return x @ self.w


def _regression():
    from torch.utils.data import DataLoader, TensorDataset
    from solar_uq.data import TargetNormalizer
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N, 2, generator=g)
    y = x @ torch.tensor([1.0, -0.5]) + torch.randn(N, generator=g)
    precision = x.T @ x + PRIOR * torch.eye(2)
    mean = torch.linalg.solve(precision, x.T @ y)
    cov = torch.linalg.inv(precision)
    ds = TensorDataset(x, y)
    train = DataLoader(ds, batch_size=N // 2, shuffle=True, generator=torch.Generator().manual_seed(1))
    return train, DataLoader(ds, batch_size=N), TargetNormalizer(0.0, 1.0), mean.numpy(), cov.numpy()


def _assert_posterior(draws, mean, cov):
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(draws.mean(0) - mean) < 0.5 * sd), (draws.mean(0), mean)
    np.testing.assert_allclose(draws.std(0), sd, rtol=0.25)


def _load_multichain():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "sgld_multichain", Path(__file__).resolve().parents[1] / "scripts" / "uq" / "sgld_multichain.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    return mc


def _run_chain(tmp_path, monkeypatch):
    import sys
    mc = _load_multichain()
    train, val, norm, mean, cov = _regression()
    monkeypatch.setattr(mc.zoo, "build_model", lambda *a, **k: _Linear())
    ckpt = tmp_path / "start.pt"
    torch.save(_Linear().state_dict(), ckpt)
    monkeypatch.setattr(sys, "argv", ["x", "--arch", "mlp", "--epochs", "4000", "--burn_in", "200", "--ckpt_every", "0",
                                      "--val_every", "4000", "--sgld_lr", "2e-4", "--sgld_lr_final", "2e-4",
                                      "--hold_lr_after_burn_in"])
    args = mc.parse_args()
    args.sgld_lr_final = None                      # constant step: the target is then exact up to O(step)
    res = mc.run_chain(0, args, {}, ckpt, 1, "cpu", train, val, torch.eye(2), norm, N)
    return res, mean, cov                          # monitored inputs = identity, so predictions = weights


def test_multichain_loop_samples_the_posterior(tmp_path, monkeypatch):
    res, mean, cov = _run_chain(tmp_path, monkeypatch)
    _assert_posterior(res["mon_preds"][200:], mean, cov)
    assert res["target"]["prior_precision"] == PRIOR and res["target"]["likelihood_scale"] == N / 2
    assert res["target"]["n_sampled_params"] == 2


def test_the_check_catches_a_mean_reduced_likelihood(tmp_path, monkeypatch):
    import pytest
    import solar_uq.sgld as S
    monkeypatch.setattr(S, "likelihood_scale", lambda n, sigma2=1.0: 1.0)
    res, mean, cov = _run_chain(tmp_path, monkeypatch)
    with pytest.raises(AssertionError):
        _assert_posterior(res["mon_preds"][200:], mean, cov)


def test_multichain_saves_the_predictive_draws(tmp_path, monkeypatch):
    import sys
    from torch.utils.data import DataLoader, TensorDataset
    mc = _load_multichain()
    train, val, norm, _, _ = _regression()
    monkeypatch.setattr(mc.zoo, "build_model", lambda *a, **k: _Linear())
    ckpt = tmp_path / "start.pt"
    torch.save(_Linear().state_dict(), ckpt)
    monkeypatch.setattr(sys, "argv", ["x", "--arch", "mlp", "--epochs", "60", "--burn_in", "10",
                                      "--ckpt_every", "20", "--val_every", "60", "--sgld_lr", "2e-4",
                                      "--save_predictions", "10"])
    args = mc.parse_args()
    eye = DataLoader(TensorDataset(torch.eye(2), torch.zeros(2)), batch_size=1)
    res = mc.run_chain(0, args, {}, ckpt, 1, "cpu", train, val, torch.eye(2), norm, N,
                       run_dir=tmp_path, pred_loaders={"val": eye, "test": eye})
    assert res["draws"]["eps"] == [19, 29, 39, 49, 59]
    for ep, v, t in zip(res["draws"]["eps"], res["draws"]["val"], res["draws"]["test"]):
        np.testing.assert_allclose(v, res["mon_preds"][ep], rtol=1e-6)    # identity inputs: predictions = weights
        np.testing.assert_array_equal(v, t)
    mc._save_chain_npz(tmp_path, 0, res)
    d = np.load(tmp_path / "chain_0.npz")
    assert d["val_draws"].shape == (5, 2) and d["draw_eps"].tolist() == [19, 29, 39, 49, 59]
    st = torch.load(tmp_path / "chain_0_state.pt", weights_only=True)    # last written at epoch 60
    assert st["draw_eps"].tolist() == [19, 29, 39, 49, 59]
    np.testing.assert_array_equal(st["test_draws"].numpy(), d["test_draws"])


def test_single_chain_loop_samples_the_posterior(tmp_path):
    from solar_uq.train_sgld import train_sgld
    train, val, norm, mean, cov = _regression()
    torch.manual_seed(3)
    out = train_sgld(_Linear(), train, val, val, norm, tmp_path, sgld_lr=2e-4, prior_precision=PRIOR,
                     burn_in=100, sample_every=8, n_samples=400)
    draws = np.stack([torch.load(p, weights_only=True)["model_state"]["w"].numpy()
                      for p in sorted(tmp_path.glob("checkpoint_*.pt"))])
    assert len(draws) == out["n_samples_collected"] == 400
    _assert_posterior(draws, mean, cov)
