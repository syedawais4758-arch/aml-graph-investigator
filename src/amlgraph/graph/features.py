"""Graph tensors + hand-crafted behavioural features.

`to_tensors` turns a World into a directed multigraph for the GNN:
  node features  x      [N, F]   static KYC (kind, account age, expected volume, country risk)
  edges          src,dst [E]
  edge features  e      [E, D]   log amount, channel one-hot, cross-border, near-CTR-threshold flag, ts
External/cash pseudo-nodes are kept (they carry signal: "money came from cash") but never scored.

`behavioural_features` computes the classic transaction-monitoring features used by
the gradient-boosting baseline (and concatenated to GNN input in the hybrid model).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..data.simulator import CHANNELS, DAY, World


@dataclass
class GraphTensors:
    node_ids: list[str]
    index: dict[str, int]
    x: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    edge_attr: torch.Tensor
    edge_ts: torch.Tensor
    y: torch.Tensor
    scored: torch.Tensor   # bool mask: real customer accounts
    txn_ids: list[str]


def _kyc(world: World) -> pd.DataFrame:
    a = world.accounts.set_index("account_id")
    return pd.DataFrame({
        "is_individual": (a.kind == "individual").astype(float),
        "is_business": (a.kind == "business").astype(float),
        "is_merchant": (a.kind == "merchant").astype(float),
        "log_age": np.log1p(a.age_days),
        "new_account": (a.age_days < 120).astype(float),
        "log_expected": np.log1p(a.expected_monthly),
        "country_risk": a.country_risk.astype(float),
    }, index=a.index)


def behavioural_features(world: World) -> pd.DataFrame:
    t = world.txns
    a = world.accounts.set_index("account_id")
    out_g, in_g = t.groupby("src"), t.groupby("dst")
    f = pd.DataFrame(index=a.index)
    f["out_cnt"] = out_g.size()
    f["in_cnt"] = in_g.size()
    f["out_amt"] = out_g.amount.sum()
    f["in_amt"] = in_g.amount.sum()
    f["uniq_out"] = out_g.dst.nunique()
    f["uniq_in"] = in_g.src.nunique()
    f["cross_out"] = t[t.cross_border].groupby("src").amount.sum()
    near = t[(t.channel == "cash_deposit") & (t.amount.between(8000, 9999.99))]
    f["near_ctr_cnt"] = near.groupby("dst").size()
    f["cash_in_amt"] = t[t.channel == "cash_deposit"].groupby("dst").amount.sum()
    f = f.fillna(0.0)
    f["pass_through"] = np.minimum(f.out_amt, f.in_amt) / np.maximum(1.0, np.maximum(f.out_amt, f.in_amt))
    f["vol_vs_expected"] = (f.in_amt + f.out_amt) / (a.expected_monthly * world.days / 30 + 1)
    # fastest 48h in->out turnover
    f["max_48h_forward"] = _max_forward_ratio(t, window=2 * DAY).reindex(f.index).fillna(0.0)
    f["in_burst_3d"] = _max_window_count(t, "dst", "src", 3 * DAY).reindex(f.index).fillna(0.0)
    f["out_burst_3d"] = _max_window_count(t, "src", "dst", 3 * DAY).reindex(f.index).fillna(0.0)
    for c in f.columns:
        if c.endswith(("_amt", "_cnt", "uniq_in", "uniq_out")) or "burst" in c:
            f[c] = np.log1p(f[c])
    return f.join(_kyc(world))


def _max_window_count(t: pd.DataFrame, key: str, other: str, window: int) -> pd.Series:
    res = {}
    for acct, g in t.groupby(key):
        ts = g.ts.to_numpy()
        j, best = 0, 0
        for i in range(len(ts)):
            while ts[i] - ts[j] > window:
                j += 1
            best = max(best, i - j + 1)
        res[acct] = best
    return pd.Series(res, dtype=float)


def _max_forward_ratio(t: pd.DataFrame, window: int) -> pd.Series:
    """Max over inbound txns of (outflow within `window` after it) / (inflow in the preceding window)."""
    res = {}
    out_by = {k: g[["ts", "amount"]].to_numpy() for k, g in t.groupby("src")}
    for acct, g in t.groupby("dst"):
        if acct not in out_by:
            continue
        ins, outs = g[["ts", "amount"]].to_numpy(), out_by[acct]
        best = 0.0
        for ts, _ in ins:
            inflow = ins[(ins[:, 0] <= ts) & (ins[:, 0] > ts - window), 1].sum()
            outflow = outs[(outs[:, 0] >= ts) & (outs[:, 0] < ts + window), 1].sum()
            if inflow > 1000:
                best = max(best, min(outflow / inflow, 1.5))
        res[acct] = best
    return pd.Series(res, dtype=float)


def to_tensors(world: World, with_behavioural: bool = False) -> GraphTensors:
    kyc = _kyc(world)
    feats = behavioural_features(world) if with_behavioural else kyc
    pseudo = sorted((set(world.txns.src) | set(world.txns.dst)) - set(kyc.index))
    node_ids = list(feats.index) + pseudo
    index = {n: i for i, n in enumerate(node_ids)}
    x = np.zeros((len(node_ids), feats.shape[1] + 2), dtype=np.float32)
    x[: len(feats), :-2] = feats.to_numpy(dtype=np.float32)
    for n in pseudo:
        x[index[n], -2 if n == "CASH" else -1] = 1.0   # cash source vs external counterparty
    t = world.txns
    ch = np.eye(len(CHANNELS), dtype=np.float32)[t.channel.map(CHANNELS.index).to_numpy()]
    ts_days = (t.ts.to_numpy() / DAY).astype(np.float32)
    e = np.column_stack([
        np.log1p(t.amount.to_numpy()).astype(np.float32) / 10,
        ch,
        t.cross_border.to_numpy(dtype=np.float32),
        t.amount.between(8000, 9999.99).to_numpy(dtype=np.float32),
    ])
    labels = world.accounts.set_index("account_id").label.reindex(node_ids).fillna(0).to_numpy()
    scored = np.zeros(len(node_ids), dtype=bool)
    scored[: len(feats)] = world.accounts.set_index("account_id").kind.reindex(feats.index).ne("merchant").to_numpy()
    return GraphTensors(
        node_ids, index, torch.tensor(x), torch.tensor(t.src.map(index).to_numpy()), torch.tensor(t.dst.map(index).to_numpy()),
        torch.tensor(e), torch.tensor(ts_days), torch.tensor(labels, dtype=torch.float32), torch.tensor(scored),
        t.txn_id.tolist(),
    )
