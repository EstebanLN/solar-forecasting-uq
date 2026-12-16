import torch

from solar_uq.input_std import InputStd


class _Echo(torch.nn.Module):
    def forward(self, *xs):
        return xs


def test_standardises_centre_and_neighbours_but_not_tabular():
    mu, sd = torch.tensor([1.0, 10.0]), torch.tensor([2.0, 5.0])
    m = InputStd(_Echo(), mu, sd)
    B, L, K, C, P = 2, 3, 4, 2, 5
    centre = mu.reshape(1, 1, C, 1, 1) + sd.reshape(1, 1, C, 1, 1) * torch.ones(B, L, C, P, P)
    neigh = mu.reshape(1, 1, 1, C, 1, 1) + sd.reshape(1, 1, 1, C, 1, 1) * torch.ones(B, L, K, C, P, P)
    tab = torch.randn(B, L, 9)
    c, n, t = m(centre, neigh, tab)
    assert torch.allclose(c, torch.ones_like(c))
    assert torch.allclose(n, torch.ones_like(n))
    assert torch.equal(t, tab)
