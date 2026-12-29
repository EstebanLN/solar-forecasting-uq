"""Hybrid satellite-only spatial encoder: convolutional (the station's window) +
GraphSAGE (K neighbouring tiles, one node each) -> concat -> LSTM.

The 16x16 window over the station is encoded convolutionally. K tiles of the same size, drawn from a
grid around it that leaves it out (scripts/data/build_neighbor_pool.py), give the regional context:
each is one node of a complete graph, described by its own convolutional embedding and by its
position, since what a cloud field means for the station depends on the side it lies on. The two
embeddings of a frame are concatenated before the LSTM.

Input : center_seq (B, L, C, P, P), neigh_seq (B, L, K, C, P, P), pos_seq (B, L, K, 2)
        positions are (south, east) offsets from the station in units of the pool's half width
Output: scalar prediction per sample (B,)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .resnet_lstm import SmallResNetEncoder
from .graphsage_lstm import sage_stack


class ConvGraphLSTM(nn.Module):
    def __init__(
        self,
        in_ch: int = 16,
        k_neighbors: int = 8,
        # center convolutional encoder
        base_c: int = 32,
        emb_c: int = 128,
        # per-neighbour convolutional encoder (node featuriser)
        base_n: int = 16,
        emb_n: int = 64,
        # graph over the K neighbour nodes
        hidden_g: int = 64,
        n_sage_layers: int = 2,
        concat_agg: bool = True,
        # temporal
        hidden_t: int = 128,
        n_lstm_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.center_enc = SmallResNetEncoder(in_ch=in_ch, base=base_c, emb_dim=emb_c)
        self.neigh_enc  = SmallResNetEncoder(in_ch=in_ch, base=base_n, emb_dim=emb_n)
        self.node_bn    = nn.BatchNorm1d(emb_n)

        self.sage = sage_stack(emb_n + 2, hidden_g, n_sage_layers, concat_agg)
        others = 1.0 - torch.eye(k_neighbors)
        self.register_buffer("adjacency", others / others.sum(1, keepdim=True).clamp_min(1.0))

        fused = emb_c + hidden_g
        self.emb_norm = nn.LayerNorm(fused)
        self.lstm = nn.LSTM(
            input_size=fused, hidden_size=hidden_t, num_layers=n_lstm_layers,
            batch_first=True, dropout=dropout if n_lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_t, hidden_t), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_t, 1),
        )

    def forward(self, center_seq: torch.Tensor, neigh_seq: torch.Tensor, pos_seq: torch.Tensor) -> torch.Tensor:
        B, L, K = neigh_seq.shape[:3]
        ce = self.center_enc(center_seq.flatten(0, 1))                       # (B*L, emb_c)
        nodes = self.node_bn(self.neigh_enc(neigh_seq.flatten(0, 2)))        # (B*L*K, emb_n)
        h = torch.cat([nodes.reshape(B * L, K, -1), pos_seq.flatten(0, 1).to(nodes.dtype)], dim=-1)
        for layer in self.sage:
            h = layer(h, self.adjacency)                                     # (B*L, K, hidden_g)
        fused = self.emb_norm(torch.cat([ce, h.mean(dim=1)], dim=-1))        # (B*L, emb_c + hidden_g)
        out, _ = self.lstm(fused.reshape(B, L, -1))
        return self.head(out[:, -1]).squeeze(-1)                             # (B,)
