import torch

from amlgraph.graph.features import to_tensors
from amlgraph.models.tgnn import FocalLoss, TemporalGNN, scatter_max, scatter_mean
from amlgraph.models.train import ranking_metrics


def test_scatter_ops():
    src = torch.tensor([[1.0], [3.0], [5.0]])
    idx = torch.tensor([0, 0, 2])
    assert scatter_mean(src, idx, 3).squeeze().tolist() == [2.0, 0.0, 5.0]
    assert scatter_max(src, idx, 3).squeeze().tolist() == [3.0, 0.0, 5.0]


def test_tensors_and_forward(world):
    g = to_tensors(world, with_behavioural=True)
    assert g.x.shape[0] == len(g.node_ids) and len(g.src) == len(world.txns) == g.edge_attr.shape[0]
    assert "CASH" in g.index and not g.scored[g.index["CASH"]]
    m = TemporalGNN(g.x.shape[1], g.edge_attr.shape[1], hidden=16)
    out = m(g.x, g.src, g.dst, g.edge_attr, g.edge_ts)
    assert out.shape == (len(g.node_ids),) and torch.isfinite(out).all()
    FocalLoss()(out[g.scored], g.y[g.scored]).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_edge_mask_zero_removes_influence(world):
    g = to_tensors(world)
    torch.manual_seed(0)
    m = TemporalGNN(g.x.shape[1], g.edge_attr.shape[1], hidden=16).eval()
    v = int(torch.nonzero(g.scored)[0])
    mask = torch.ones(len(g.src))
    mask[(g.src == v) | (g.dst == v)] = 0
    with torch.no_grad():
        full = m(g.x, g.src, g.dst, g.edge_attr, g.edge_ts)[v]
        cut = m(g.x, g.src, g.dst, g.edge_attr, g.edge_ts, edge_mask=mask)[v]
    assert full != cut


def test_ranking_metrics():
    import numpy as np

    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    r = ranking_metrics(y, np.array([0.9, 0.1, 0.2, 0.8, 0, 0, 0, 0, 0, 0]), k_frac=0.2)
    assert r["recall@2"] == 1.0 and r["precision@2"] == 1.0 and r["pr_auc"] == 1.0


def test_trained_gnn_beats_chance(trained, world):
    from sklearn.metrics import average_precision_score

    from amlgraph.models.train import gnn_scores

    model, std = trained
    g = to_tensors(world)
    s = gnn_scores(model, std, g)[g.scored.numpy()]
    y = g.y[g.scored].numpy()
    assert average_precision_score(y, s) > 3 * y.mean()   # inductive: trained on another world
