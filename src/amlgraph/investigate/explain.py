"""Edge attribution for the temporal GNN.

Saliency: the model multiplies every message by an edge mask m_e (1 by default).
∂score_v/∂m_e is a first-order estimate of how much the account's score depends
on transaction e. We rank the account's incident edges by it, then *verify* the
top-k set by actually removing those edges (occlusion) and re-scoring, so the
reported importance is a measured counterfactual, not just a gradient.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..graph.features import GraphTensors


@dataclass
class Attribution:
    account: str
    score: float
    top_edges: list[tuple[str, float]]      # (txn_id, saliency)
    score_without_top: float


def attribute(model, std, g: GraphTensors, account: str, k: int = 10) -> Attribution:
    v = g.index[account]
    x = std(g.x)
    mask = torch.ones(len(g.src), requires_grad=True)
    model.eval()
    logit = model(x, g.src, g.dst, g.edge_attr, g.edge_ts, edge_mask=mask)[v]
    logit.backward()
    incident = torch.nonzero((g.src == v) | (g.dst == v)).squeeze(1)
    sal = mask.grad[incident]
    order = torch.argsort(sal, descending=True)[:k]
    top = incident[order]
    with torch.no_grad():
        m2 = torch.ones(len(g.src))
        m2[top] = 0.0
        without = torch.sigmoid(model(x, g.src, g.dst, g.edge_attr, g.edge_ts, edge_mask=m2)[v]).item()
    return Attribution(account, torch.sigmoid(logit).item(),
                       [(g.txn_ids[i], float(mask.grad[i])) for i in top.tolist()], without)
