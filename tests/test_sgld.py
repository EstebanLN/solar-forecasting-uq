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
