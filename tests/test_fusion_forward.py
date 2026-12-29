"""Forward-pass smoke tests for the fusion architecture.

Run from project root:
    .venv/bin/python -m pytest tests/test_fusion_forward.py -v

All tests use synthetic random tensors — no real data or GPU required.
"""
from __future__ import annotations

import torch

from solar_uq.models.fusion.tabular_projector import TabularProjector
from solar_uq.models.fusion.fusion_resnet_lstm import FusionResNetLSTM
from solar_uq.models.fusion.fusion_graphsage_lstm import FusionGraphSAGE_LSTM
from solar_uq.models.graphsage_lstm import grid_adjacency


# ─────────────────────────────────────────────────────────────────────────────
# TabularProjector
# ─────────────────────────────────────────────────────────────────────────────

def test_tab_projector_residual():
    """Output shape must match d_emb exactly (needed for residual addition)."""
    B, L, d_tab, d_emb = 4, 6, 9, 128
    proj = TabularProjector(d_tab=d_tab, d_emb=d_emb, hidden=64)
    tab  = torch.randn(B, L, d_tab)
    out  = proj(tab)
    assert out.shape == (B, L, d_emb), f"Expected ({B},{L},{d_emb}), got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in TabularProjector output"


# ─────────────────────────────────────────────────────────────────────────────
# FusionResNetLSTM
# ─────────────────────────────────────────────────────────────────────────────

def test_fusion_resnet_forward():
    """End-to-end forward pass: output is (B,) with no NaNs."""
    B, L, C, P = 2, 4, 16, 8
    d_tab = 9
    model = FusionResNetLSTM(
        in_ch=C, base=16, emb_dim=64, d_tab=d_tab,
        tab_hidden=32, hidden_t=32, n_lstm_layers=1, dropout=0.0,
    )
    model.eval()
    x_seq   = torch.randn(B, L, C, P, P)
    tab_seq = torch.randn(B, L, d_tab)
    with torch.no_grad():
        out = model(x_seq, tab_seq)
    assert out.shape == (B,), f"Expected ({B},), got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in FusionResNetLSTM output"


def test_fusion_resnet_freeze_encoder():
    """freeze_encoder=True leaves encoder parameters with requires_grad=False."""
    model = FusionResNetLSTM(
        in_ch=16, base=16, emb_dim=64, d_tab=9,
        tab_hidden=32, hidden_t=32, freeze_encoder=True,
    )
    for name, param in model.encoder.named_parameters():
        assert not param.requires_grad, f"Encoder param {name} should be frozen"
    for name, param in model.tab_proj.named_parameters():
        assert param.requires_grad, f"tab_proj param {name} should be trainable"


# ─────────────────────────────────────────────────────────────────────────────
# FusionGraphSAGE_LSTM
# ─────────────────────────────────────────────────────────────────────────────

def test_fusion_graphsage_forward():
    """End-to-end forward pass with B=2, L=4, N=64 nodes: output is (B,), no NaNs."""
    B, L, P, C = 2, 4, 8, 16
    N     = P * P   # 64 nodes
    d_tab = 9
    model = FusionGraphSAGE_LSTM(
        grid_adjacency(P), d_tab=d_tab, tab_hidden=32, in_dim=C, hidden_g=32, n_sage_layers=2, hidden_t=32,
        n_lstm_layers=1, dropout_head=0.0, concat_agg=True,
    )
    model.eval()
    x_seq   = torch.randn(B, L, N, C)
    tab_seq = torch.randn(B, L, d_tab)
    with torch.no_grad():
        out = model(x_seq, tab_seq)
    assert out.shape == (B,), f"Expected ({B},), got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in FusionGraphSAGE_LSTM output"
