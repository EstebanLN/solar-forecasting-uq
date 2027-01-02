"""MC dropout samples every dropout the network was trained with, and nothing else."""
import importlib.util
from pathlib import Path

import pytest
import torch

from solar_uq import zoo

from .test_zoo import build, feed

spec = importlib.util.spec_from_file_location(
    "mc_dropout_script", Path(__file__).resolve().parents[1] / "scripts" / "uq" / "mc_dropout.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


@pytest.mark.parametrize("arch", zoo.ARCHS)
def test_every_dropout_is_on_and_the_normalisation_is_not(arch):
    model, x = build(arch), feed(arch)
    script.enable_mc_dropout(model)
    assert not any(m.training for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    with torch.no_grad():
        assert not torch.equal(model(*x), model(*x))
        for m in model.modules():                      # leaves only the dropout between the LSTM layers
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        recurrent = any(isinstance(m, torch.nn.LSTM) for m in model.modules())
        assert torch.equal(model(*x), model(*x)) != recurrent
