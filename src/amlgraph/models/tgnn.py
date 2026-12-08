"""Temporal, edge-aware, direction-aware message-passing GNN in plain PyTorch.

No PyG/DGL dependency: message passing is `index_add_` (sum/mean) and
`scatter_reduce` (max) over an edge list, so the model runs anywhere torch runs.

Layer l (separately for inbound and outbound edges, because laundering is directional:
"many in, few out" and "few in, many out" mean different things):

    m_uv = MLP_dir([h_u, e_uv, φ(t_uv)])               message on edge u->v
    a_v  = [mean_u m_uv , max_u m_uv]                    multi-aggregation
    h_v' = LayerNorm(h_v + MLP([h_v, a_v^in, a_v^out]))  residual update

φ(t) is a learnable Time2Vec / Bochner time encoding (Kazemi et al. 2019; Xu et al. TGAT
2020) applied to the transaction timestamp *relative to the node's other transactions*
(t minus the mean edge time at the receiving node), so bursts and rapid forwarding are
representable regardless of absolute calendar position.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Time2Vec(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, dim - 1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.unsqueeze(-1)
        return torch.cat([self.lin(t), torch.sin(self.per(t))], -1)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, src.shape[1], device=src.device, dtype=src.dtype).index_add_(0, index, src)
    cnt = torch.zeros(n, device=src.device, dtype=src.dtype).index_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    return out / cnt.clamp(min=1).unsqueeze(1)


def scatter_max(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.full((n, src.shape[1]), float("-inf"), device=src.device, dtype=src.dtype)
    out = out.scatter_reduce(0, index.unsqueeze(1).expand_as(src), src, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


class DirectionalLayer(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, time_dim: int, dropout: float):
        super().__init__()
        msg_in = hidden + edge_dim + time_dim
        self.msg_in = nn.Sequential(nn.Linear(msg_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.msg_out = nn.Sequential(nn.Linear(msg_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.update = nn.Sequential(nn.Linear(5 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, src, dst, e, tenc, edge_mask=None):
        n = h.shape[0]
        w = None if edge_mask is None else edge_mask.unsqueeze(1)
        m_in = self.msg_in(torch.cat([h[src], e, tenc], -1))      # message to dst from src
        m_out = self.msg_out(torch.cat([h[dst], e, tenc], -1))    # message to src from dst
        if w is not None:
            m_in, m_out = m_in * w, m_out * w
        agg = torch.cat([scatter_mean(m_in, dst, n), scatter_max(m_in, dst, n),
                         scatter_mean(m_out, src, n), scatter_max(m_out, src, n)], -1)
        return self.norm(h + self.update(torch.cat([h, agg], -1)))


class TemporalGNN(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 64, layers: int = 2, time_dim: int = 8, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(node_dim, hidden), nn.GELU())
        self.t2v = Time2Vec(time_dim)
        self.layers = nn.ModuleList(DirectionalLayer(hidden, edge_dim, time_dim, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, src, dst, edge_attr, edge_ts, edge_mask=None) -> torch.Tensor:
        n = x.shape[0]
        # time relative to the receiving node's mean transaction time (burst structure, not calendar)
        t_mean = scatter_mean(edge_ts.unsqueeze(1), dst, n).squeeze(1)
        tenc = self.t2v(edge_ts - t_mean[dst])
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, src, dst, edge_attr, tenc, edge_mask)
        return self.head(h).squeeze(-1)


class FocalLoss(nn.Module):
    """Focal loss (Lin et al. 2017) for ~2% positive rate."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, y):
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        pt = p * y + (1 - p) * (1 - y)
        a = self.alpha * y + (1 - self.alpha) * (1 - y)
        return (a * (1 - pt) ** self.gamma * ce).mean()
