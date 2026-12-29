"""The band standardisation travels with the model and is applied once."""
import torch

from solar_uq.input_std import InputStd

BANDS = {"mean": [float(i) for i in range(16)], "std": [0.5 + i for i in range(16)]}


class _Echo(torch.nn.Module):
    def forward(self, *xs):
        return xs


def test_every_layout_is_standardised_and_the_rest_passes_through():
    mu, sd = torch.tensor(BANDS["mean"]), torch.tensor(BANDS["std"])
    x = mu + 2 * sd * torch.ones(2, 3, 4, 5, 5, 16)                # bands last
    centre, tiles, nodes = x[:, :, 0].movedim(-1, 2), x.movedim(-1, 3), x[:, :, 0].flatten(2, 3)
    tab, position = torch.randn(2, 3, 9), torch.randn(2, 3, 4, 2)
    m = InputStd(_Echo(), BANDS)
    c, n, p = m(centre, tiles, position)
    assert torch.allclose(c, torch.tensor(2.0)) and torch.allclose(n, torch.tensor(2.0)) and torch.equal(p, position)
    g, t = m(nodes, tab)
    assert torch.allclose(g, torch.tensor(2.0)) and torch.equal(t, tab)


def test_a_model_without_statistics_predicts_nan_until_a_checkpoint_brings_them():
    m = InputStd(_Echo())
    x = torch.ones(1, 2, 16, 4, 4)
    assert m(x)[0].isnan().all()
    m.load_state_dict(InputStd(_Echo(), BANDS).state_dict())
    assert torch.equal(m(x)[0], InputStd(_Echo(), BANDS)(x)[0])
