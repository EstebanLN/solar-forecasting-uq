"""GraphSAGE spatial encoder + LSTM temporal encoder over the pixels of the station's window.

Each pixel is a node. A layer combines the node with the weighted mean of its neighbours, the
embeddings of a frame are averaged over its nodes, and an LSTM reads the sequence of frames. All the
frames of a batch share one graph, stored as its row-normalised adjacency, so every layer is one
matrix product over all of them at once.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Neighbours of an interior pixel -> squared radius that holds exactly that many. These are the four
# smallest complete shells, so no neighbourhood favours a direction.
SHELLS = {4: 1, 8: 2, 12: 4, 20: 5}


def grid_adjacency(patch: int, k: int = 8, weighted: bool = True) -> torch.Tensor:
    """(N, N) row-normalised adjacency of a patch x patch pixel grid, N = patch * patch.

    A node aggregates every pixel within the radius that gives ``k`` neighbours in the interior;
    next to the border it keeps those that exist. Weights are 1 / distance, or equal.
    """
    r = torch.arange(patch, dtype=torch.float32)
    xy = torch.cartesian_prod(r, r)
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    a = ((d2 > 0) & (d2 <= SHELLS[k])).float()
    if weighted:
        a = a / d2.sqrt().clamp_min(1.0)
    return a / a.sum(1, keepdim=True)


class GraphSAGELayer(nn.Module):
    """Single GraphSAGE layer on (..., N, F) nodes that share the (N, N) row-normalised adjacency.

    concat_agg=True (standard SAGEConv):  out = Linear(concat([x_self, mean(x_neighbours)]))
    concat_agg=False (additive form):     out = Linear_self(x_self) + Linear_nei(mean(x_neighbours))
    Both followed by ReLU.
    """

    def __init__(self, in_dim: int, out_dim: int, concat_agg: bool = True):
        super().__init__()
        self.concat_agg = concat_agg
        if concat_agg:
            self.lin = nn.Linear(in_dim * 2, out_dim)
        else:
            self.lin_self = nn.Linear(in_dim, out_dim)
            self.lin_nei  = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        nei_mean = adjacency @ x
        if self.concat_agg:
            return torch.relu(self.lin(torch.cat([x, nei_mean], dim=-1)))
        return torch.relu(self.lin_self(x) + self.lin_nei(nei_mean))


def sage_stack(in_dim: int, hidden: int, n_layers: int, concat_agg: bool) -> nn.ModuleList:
    return nn.ModuleList(GraphSAGELayer(hidden if i else in_dim, hidden, concat_agg) for i in range(n_layers))


class GraphSAGE_LSTM(nn.Module):
    """
    GraphSAGE spatial encoder (per time step) → mean readout → LayerNorm
    → LSTM temporal encoder → MLP head.

    Input : x_seq (B, L, N=P*P, C=16)
    Output: scalar prediction per sample (B,)
    """

    def __init__(
        self,
        adjacency: torch.Tensor,
        in_dim: int = 16,
        hidden_g: int = 64,
        n_sage_layers: int = 2,
        hidden_t: int = 64,
        n_lstm_layers: int = 1,
        dropout_head: float = 0.0,
        concat_agg: bool = True,
    ):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.sage_layers = sage_stack(in_dim, hidden_g, n_sage_layers, concat_agg)
        self.emb_norm = nn.LayerNorm(hidden_g)
        self.lstm = nn.LSTM(
            input_size=hidden_g,
            hidden_size=hidden_t,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=dropout_head if n_lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_t, hidden_t),
            nn.ReLU(),
            nn.Dropout(dropout_head),
            nn.Linear(hidden_t, 1),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, hidden_g): mean over the nodes of each frame after the GraphSAGE layers."""
        for layer in self.sage_layers:
            x = layer(x, self.adjacency)
        return x.mean(dim=2)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.emb_norm(self.embed(x_seq)))       # (B, L, hidden_t)
        return self.head(out[:, -1]).squeeze(-1)                    # (B,)
