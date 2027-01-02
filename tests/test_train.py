"""Numerical settings every training shares, and what its log records."""
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from solar_uq.data import TargetNormalizer
from solar_uq.train import seed_everything, train_one_model


def test_vanishing_numbers_are_rounded_to_zero():
    x = torch.full((64,), 1e-30)
    torch.set_flush_denormal(False)
    assert (x * 1e-10 != 0).all()       # 1e-40, a denormal in single precision
    seed_everything(1)
    assert (x * 1e-10 == 0).all()


def test_the_log_holds_the_error_without_the_penalty():
    """lottery_ticket.py tells a collapsed round by it, and a large penalty would pass for one."""
    torch.manual_seed(0)
    x, y = torch.randn(64, 3), 100 + torch.randn(64)
    loader, model = DataLoader(TensorDataset(x, y), batch_size=16), torch.nn.Sequential(torch.nn.Linear(3, 1), torch.nn.Flatten(0))
    want = ((model(x) - y) ** 2).mean().item()
    log = train_one_model(model, loader, loader, TargetNormalizer(0.0, 1.0), lr=0.0, weight_decay=0.0, l1_reg=10.0,
                          use_amp=False, epochs=1)["train_log"]
    assert log[0]["train_mse_norm"] == pytest.approx(want, rel=1e-4)
