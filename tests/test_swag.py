"""The SWAG samples have the covariance of equation 1 of Maddox et al. (2019)."""
import torch

from solar_uq.swag import SWAG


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
