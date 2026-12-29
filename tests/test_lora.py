"""LoRA adapters for SGLD: they start at the MAP function and only they move."""
import torch
import torch.nn as nn

from solar_uq import lora
from solar_uq.lora import apply_lora, lora_parameters
from solar_uq.sgld import SGLD, sampling_mode


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(12, 32), nn.BatchNorm1d(32), nn.ReLU(),
                         nn.Linear(32, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))


def test_starts_at_map_and_freezes_base():
    m = _model().eval()
    x = torch.randn(16, 12)
    y0 = m(x).detach()
    info = apply_lora(m, rank=8, n_last=2)
    assert [d["layer"] for d in info] == ["3", "6"]
    assert [d["rank"] for d in info] == [8, 1]           # rank capped for Linear(32, 1)
    assert torch.equal(m(x), y0)                          # B = 0 -> same function
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable == {"3.lora_A", "3.lora_B", "6.lora_A", "6.lora_B"}
    assert len(lora_parameters(m)) == 4


def test_sgld_moves_only_adapters_and_bn_stats_stay():
    m = _model()
    apply_lora(m, rank=8, n_last=2)
    base = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    bn_mean = m[1].running_mean.clone()
    opt = SGLD(lora_parameters(m), lr=1e-3, weight_decay=10.0)
    x, y = torch.randn(64, 12), torch.randn(64)
    for _ in range(5):
        sampling_mode(m)
        opt.zero_grad()
        nn.functional.mse_loss(m(x).squeeze(-1), y).backward()
        opt.step()
    for n, p in m.named_parameters():
        if n in base:
            assert torch.equal(p, base[n]), n
    assert torch.equal(m[1].running_mean, bn_mean)
    assert m[6].lora_B.abs().sum() > 0                    # the adapters did move


def test_sampling_the_head_is_sampling_the_network():
    """The same noise and minibatches give the same chain through the whole network and through its head."""
    import copy

    from torch.utils.data import DataLoader, TensorDataset

    from solar_uq.models.resnet_lstm import ResNetLSTM
    from solar_uq.sgld import SGLD, sampling_mode

    torch.manual_seed(0)
    whole = ResNetLSTM(in_ch=4, base=4, emb_dim=8, hidden_t=8, dropout=0.3).double()
    whole(torch.randn(16, 3, 4, 8, 8, dtype=torch.float64))                      # moves the BatchNorm statistics
    lora.apply_lora(whole, rank=4)
    x, y = torch.randn(40, 3, 4, 8, 8, dtype=torch.float64), torch.randn(40, dtype=torch.float64)
    split = copy.deepcopy(whole)
    head = lora.Head(split)
    h, targets = lora.frozen_features(split, head, DataLoader(TensorDataset(x, y), batch_size=7), "cpu")
    assert torch.equal(targets, y) and h.shape == (40, 8)

    def chain(model, inputs):
        batches = lora.Batches(inputs, y, 16, torch.Generator().manual_seed(3))
        assert len(batches) == 3
        opt = SGLD(lora.lora_parameters(model), lr=1e-4, weight_decay=10.0)
        torch.manual_seed(1)
        for _ in range(5):
            for xb, yb in batches:
                sampling_mode(model)
                opt.zero_grad()
                (20 * (model(xb) - yb) ** 2).mean().backward()
                opt.step()
        return [p.detach() for p in lora.lora_parameters(model)]

    for a, b in zip(chain(whole, x), chain(head, h)):
        torch.testing.assert_close(a, b)


def test_a_head_that_misses_a_step_is_refused():
    import pytest
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1))
    lora.apply_lora(model, rank=2)
    outer = torch.nn.Sequential(model, torch.nn.Flatten(0), torch.nn.Tanh())
    with pytest.raises(RuntimeError, match="does not repeat"):
        lora.frozen_features(outer, lora.Head(outer), [(torch.randn(3, 4), torch.zeros(3))], "cpu")
