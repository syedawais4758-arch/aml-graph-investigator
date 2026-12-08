import os

import pytest
import torch

from amlgraph.data.simulator import simulate


@pytest.fixture(scope="session")
def world():
    return simulate(n_individuals=400, n_business=30, n_merchants=10, days=40, typology_rate=0.08, seed=7)


@pytest.fixture(scope="session")
def trained(world):
    """Small GNN trained on a different world so investigator tests exercise a real model."""
    from amlgraph.graph.features import to_tensors
    from amlgraph.models.train import train_gnn

    wa = simulate(n_individuals=400, n_business=30, n_merchants=10, days=40, typology_rate=0.08, seed=3)
    g = to_tensors(wa)
    m = g.scored.clone()
    tr, va = m.clone(), m.clone()
    idx = torch.nonzero(m).squeeze(1)
    tr[idx[1::4]] = False
    va = m & ~tr
    model, std, _ = train_gnn(g, tr, va, epochs=60, patience=60, log=lambda *_: None)
    return model, std


def pytest_collection_modifyitems(config, items):
    """One flat test directory; categories come from markers, not folders.

    * slow  - auto-applied to any test that needs the trained-GNN fixture (minutes on CPU)
    * model - Hugging Face drafters/NLI; skipped unless RUN_MODEL_TESTS=1
    """
    skip_model = pytest.mark.skip(reason="set RUN_MODEL_TESTS=1 to run Hugging Face model tests")
    for item in items:
        if "trained" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.slow)
        if "model" in item.keywords and os.getenv("RUN_MODEL_TESTS") != "1":
            item.add_marker(skip_model)
