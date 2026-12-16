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


def test_standardises_graph_nodes_with_bands_last():
    mu, sd = torch.tensor([1.0, 10.0, -3.0]), torch.tensor([2.0, 5.0, 0.5])
    m = InputStd(_Echo(), mu, sd)
    nodes = mu + sd * torch.ones(2, 4, 256, 3)
    (out,) = m(nodes)
    assert torch.allclose(out, torch.ones_like(out))


def test_band_stats_reads_bands_from_either_layout():
    from torch.utils.data import TensorDataset
    from solar_uq.input_std import band_stats
    g = torch.Generator().manual_seed(0)
    patches = torch.randn(64, 3, 2, 4, 4, generator=g) * torch.tensor([1.0, 3.0]).reshape(1, 1, 2, 1, 1) + 5
    nodes = patches.permute(0, 1, 3, 4, 2).reshape(64, 3, 16, 2)
    y = torch.zeros(64)
    mu_p, sd_p = band_stats(TensorDataset(patches, y), n_batches=1, bs=64)
    mu_n, sd_n = band_stats(TensorDataset(nodes, y), n_batches=1, bs=64)
    assert mu_p.shape == mu_n.shape == (2,)
    assert torch.allclose(mu_p, mu_n) and torch.allclose(sd_p, sd_n)
