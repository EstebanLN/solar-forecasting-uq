"""FusionGraphSAGE_LSTM: GraphSAGE spatial encoder fused with surface tabular features.

After the per-frame mean readout, the tabular projection is residually added to
the graph-level embedding before the temporal encoder:

    g_l = mean_readout(GraphSAGE(nodes_l))   # (B, hidden_g)
    p_l = TabularProjector(tab_l)             # (B, hidden_g)
    z_l = LayerNorm(g_l + p_l)                # (B, hidden_g)
    ...stack L steps -> LSTM -> head -> (B,)
"""
from __future__ import annotations

import torch

from solar_uq.models.fusion.tabular_projector import TabularProjector
from solar_uq.models.graphsage_lstm import GraphSAGE_LSTM


class FusionGraphSAGE_LSTM(GraphSAGE_LSTM):
    """GraphSAGE_LSTM with the surface features fused after the readout.

    Input:
        x_seq   : (B, L, N=P*P, C=16) — node feature sequences
        tab_seq : (B, L, D_tab)       — surface tabular features
    Output:
        (B,) — normalised GHI prediction per sample
    """

    def __init__(self, adjacency: torch.Tensor, d_tab: int, tab_hidden: int = 64, **kw) -> None:
        super().__init__(adjacency, **kw)
        self.tab_proj = TabularProjector(d_tab=d_tab, d_emb=self.emb_norm.normalized_shape[0], hidden=tab_hidden)
        self.head = self._modules.pop("head")      # stays the last module: solar_uq.lora adapts the last layers

    def forward(self, x_seq: torch.Tensor, tab_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.emb_norm(self.embed(x_seq) + self.tab_proj(tab_seq)))
        return self.head(out[:, -1]).squeeze(-1)
