"""Rule-based typology detectors that return *evidence*: the exact transactions behind each hit.

These play two roles: (1) the incumbent rules baseline that GNN scoring is compared
against, and (2) the evidence layer of the investigator: every SAR claim must cite
transactions a detector (or the ledger) can reproduce.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import pandas as pd

from ..data.simulator import DAY

CTR_THRESHOLD = 10_000


@dataclass
class Hit:
    typology: str
    account: str
    txn_ids: list[str]
    facts: dict = field(default_factory=dict)


def structuring(t: pd.DataFrame, account: str | None = None, window_days: int = 7, min_count: int = 3) -> list[Hit]:
    cash = t[(t.channel == "cash_deposit") & (t.amount >= 0.8 * CTR_THRESHOLD) & (t.amount < CTR_THRESHOLD)]
    if account:
        cash = cash[cash.dst == account]
    hits = []
    for acct, g in cash.groupby("dst"):
        g = g.sort_values("ts")
        ts = g.ts.to_numpy()
        for i in range(len(g)):
            w = g[(ts >= ts[i]) & (ts < ts[i] + window_days * DAY)]
            if len(w) >= min_count and w.amount.sum() > CTR_THRESHOLD:
                hits.append(Hit("structuring", acct, w.txn_id.tolist(),
                                {"deposits": len(w), "total": round(w.amount.sum(), 2),
                                 "max_single": round(w.amount.max(), 2), "window_days": window_days}))
                break
    return hits


def fan_in_forward(t: pd.DataFrame, account: str | None = None, window_days: int = 3, min_senders: int = 8,
                   forward_ratio: float = 0.8) -> list[Hit]:
    p2p = t[t.channel.isin(["p2p", "ach"])]
    if account:
        p2p = p2p[p2p.dst == account]
    hits = []
    for acct, g in p2p.groupby("dst"):
        g = g.sort_values("ts")
        ts = g.ts.to_numpy()
        for i in range(len(g)):
            w = g[(ts >= ts[i]) & (ts < ts[i] + window_days * DAY)]
            if w.src.nunique() < min_senders:
                continue
            end = w.ts.max()
            out = t[(t.src == acct) & (t.ts >= ts[i]) & (t.ts < end + 2 * DAY)]
            ratio = out.amount.sum() / w.amount.sum()
            if ratio >= forward_ratio:
                hits.append(Hit("fan_in_mule", acct, w.txn_id.tolist() + out.txn_id.tolist(),
                                {"senders": int(w.src.nunique()), "inbound_total": round(w.amount.sum(), 2),
                                 "forwarded_total": round(out.amount.sum(), 2), "forward_ratio": round(ratio, 3)}))
                break
    return hits


def fan_out(t: pd.DataFrame, account: str | None = None, window_days: int = 3, min_recipients: int = 8) -> list[Hit]:
    out = t[t.channel.isin(["p2p", "ach"])]
    if account:
        out = out[out.src == account]
    hits = []
    for acct, g in out.groupby("src"):
        g = g.sort_values("ts")
        ts = g.ts.to_numpy()
        for i in range(len(g)):
            w = g[(ts >= ts[i]) & (ts < ts[i] + window_days * DAY)]
            if w.dst.nunique() >= min_recipients:
                inbound = t[(t.dst == acct) & (t.ts <= w.ts.min()) & (t.ts > w.ts.min() - 2 * DAY)]
                hits.append(Hit("fan_out", acct, inbound.txn_id.tolist() + w.txn_id.tolist(),
                                {"recipients": int(w.dst.nunique()), "outbound_total": round(w.amount.sum(), 2),
                                 "preceding_inbound": round(inbound.amount.sum(), 2)}))
                break
    return hits


def cycles(t: pd.DataFrame, account: str | None = None, max_len: int = 5, window_days: int = 7,
           min_amount: float = 5_000) -> list[Hit]:
    """Temporally ordered cycles: each hop happens after the previous one, all within the window."""
    big = t[(t.amount >= min_amount) & ~t.src.isin(["CASH"]) & ~t.dst.str.startswith("X")]
    g = nx.DiGraph()
    for r in big.itertuples(index=False):
        g.add_edge(r.src, r.dst)
    hits, seen = [], set()
    nodes = [account] if account else None
    for cyc in nx.simple_cycles(g, length_bound=max_len):
        if len(cyc) < 3 or (nodes and account not in cyc):
            continue
        key = frozenset(cyc)
        if key in seen:
            continue
        chain = _temporal_chain(big, cyc, window_days)
        if chain:
            seen.add(key)
            for acct in cyc:
                hits.append(Hit("cycle", acct, [c.txn_id for c in chain],
                                {"ring": cyc, "hops": len(chain), "start_amount": round(chain[0].amount, 2),
                                 "end_amount": round(chain[-1].amount, 2)}))
    return hits


def _temporal_chain(big: pd.DataFrame, cyc: list[str], window_days: int):
    """Find hops around the cycle in time order (any starting rotation) within the window."""
    edges = {(cyc[k], cyc[(k + 1) % len(cyc)]): big[(big.src == cyc[k]) & (big.dst == cyc[(k + 1) % len(cyc)])].sort_values("ts")
             for k in range(len(cyc))}
    for r in range(len(cyc)):
        rot = cyc[r:] + cyc[:r]
        hops = [edges[(rot[k], rot[(k + 1) % len(rot)])] for k in range(len(rot))]
        for row in hops[0].itertuples(index=False):
            chain, t_prev = [row], row.ts
            for e in hops[1:]:
                nxt = e[(e.ts >= t_prev) & (e.ts <= row.ts + window_days * DAY)]
                if nxt.empty:
                    break
                chain.append(next(nxt.itertuples(index=False)))
                t_prev = chain[-1].ts
            if len(chain) == len(rot):
                return chain
    return None


DETECTORS = {"structuring": structuring, "fan_in_mule": fan_in_forward, "fan_out": fan_out, "cycle": cycles}


def run_all(t: pd.DataFrame, account: str | None = None) -> list[Hit]:
    return [h for fn in DETECTORS.values() for h in fn(t, account)]


def rule_scores(t: pd.DataFrame, accounts: list[str]) -> pd.Series:
    """Incumbent-rules baseline: number of typology rules an account trips."""
    s = pd.Series(0.0, index=accounts)
    for h in run_all(t):
        if h.account in s.index:
            s[h.account] += 1
    return s
