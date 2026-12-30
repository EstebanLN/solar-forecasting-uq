"""Numerical settings every training shares."""
import torch

from solar_uq.train import seed_everything


def test_vanishing_numbers_are_rounded_to_zero():
    x = torch.full((64,), 1e-30)
    torch.set_flush_denormal(False)
    assert (x * 1e-10 != 0).all()       # 1e-40, a denormal in single precision
    seed_everything(1)
    assert (x * 1e-10 == 0).all()
