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
