from amlgraph.data.simulator import TYPOLOGIES, simulate
from amlgraph.detect.typologies import cycles, fan_in_forward, run_all, structuring


def test_deterministic_and_labelled(world):
    w2 = simulate(n_individuals=400, n_business=30, n_merchants=10, days=40, typology_rate=0.08, seed=7)
    assert world.txns.equals(w2.txns)
    assert set(world.accounts.typology.dropna()) == set(TYPOLOGIES)
    assert (world.txns.src != world.txns.dst).all()


def test_structuring_amounts_below_threshold(world):
    s = world.txns[world.txns.typology == "structuring"]
    dep = s[s.channel == "cash_deposit"]
    assert (dep.amount < 10_000).all() and (dep.amount >= 8_000).all()


def test_detectors_recover_injected_typologies(world):
    a = world.accounts.set_index("account_id")
    for fn, typ in ((structuring, "structuring"), (fan_in_forward, "fan_in_mule"), (cycles, "cycle")):
        truth = set(a.index[a.typology == typ])
        found = {h.account for h in fn(world.txns)}
        assert len(truth & found) / len(truth) >= 0.8, typ


def test_hits_cite_real_transactions(world):
    ids = set(world.txns.txn_id)
    for h in run_all(world.txns):
        assert h.txn_ids and set(h.txn_ids) <= ids


def test_cash_business_not_structuring(world):
    a = world.accounts.set_index("account_id")
    flagged = {h.account for h in structuring(world.txns)}
    assert not {x for x in flagged if a.loc[x, "kind"] == "business"}
