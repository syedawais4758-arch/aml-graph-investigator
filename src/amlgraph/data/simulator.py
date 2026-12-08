"""Transaction-network simulator with labelled laundering typologies and hard benign negatives.

Real AML labels are scarce, delayed and confidential, so research on transaction
graphs relies on simulators (e.g. IBM AMLworld, AMLSim). This one is small enough
to run in seconds but keeps the properties that make the problem hard:

Benign behaviour
  salary (employer fan-out), rent, card spend at merchants, P2P among friends,
  small cash deposits, cash-intensive businesses with large irregular deposits,
  merchants with massive legitimate fan-in.
Laundering typologies (FATF / FinCEN red-flag patterns)
  structuring     repeated cash deposits just under the $10,000 CTR threshold, then a wire out
  fan_in_mule     many unrelated senders -> mule -> rapid forward (>= 85% within 48h)
  fan_out         one large inbound split to many recipients within days
  cycle           A -> B -> C (-> D) -> A, amounts decaying a few % per hop, repeated
Benign hard negatives look like typologies to rules (payroll is fan-out, merchants are
fan-in, cash businesses deposit cash), so a model must use context, not one feature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DAY = 86_400
CHANNELS = ["cash_deposit", "wire", "ach", "p2p", "card"]
TYPOLOGIES = ["structuring", "fan_in_mule", "fan_out", "cycle"]


@dataclass
class World:
    accounts: pd.DataFrame          # account_id, kind, age_days, expected_monthly, country_risk, label, typology
    txns: pd.DataFrame              # txn_id, ts, src, dst, amount, channel, cross_border, typology
    days: int
    meta: dict = field(default_factory=dict)


class _Builder:
    def __init__(self, rng: np.random.Generator, days: int):
        self.rng, self.days = rng, days
        self.rows: list[tuple] = []

    def t(self, day_lo: float = 0, day_hi: float | None = None) -> int:
        hi = self.days if day_hi is None else min(day_hi, self.days)
        return int(self.rng.uniform(day_lo, hi) * DAY)

    def add(self, ts, src, dst, amount, channel, cross=False, typ=None):
        self.rows.append((int(ts), src, dst, round(float(amount), 2), channel, bool(cross), typ))


def simulate(n_individuals: int = 2500, n_business: int = 150, n_merchants: int = 40, days: int = 60,
             typology_rate: float = 0.02, seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    b = _Builder(rng, days)
    ind = [f"I{i:05d}" for i in range(n_individuals)]
    biz = [f"B{i:04d}" for i in range(n_business)]
    mer = [f"M{i:03d}" for i in range(n_merchants)]
    ext = [f"X{i:03d}" for i in range(60)]        # external / foreign counterparties
    acc = {a: {"kind": "individual", "age_days": int(rng.gamma(3, 500)) + 30, "expected_monthly": float(rng.lognormal(8.2, 0.5)),
               "country_risk": int(rng.uniform() < 0.05), "typology": None} for a in ind}
    acc.update({a: {"kind": "business", "age_days": int(rng.gamma(4, 700)) + 90, "expected_monthly": float(rng.lognormal(11, 0.8)),
                    "country_risk": int(rng.uniform() < 0.05), "typology": None} for a in biz})
    acc.update({a: {"kind": "merchant", "age_days": int(rng.gamma(5, 800)) + 180, "expected_monthly": float(rng.lognormal(12.5, 0.6)),
                    "country_risk": 0, "typology": None} for a in mer})

    # ---------------- benign
    employer = {a: rng.choice(biz) for a in ind}
    friends = {a: rng.choice(ind, size=rng.integers(2, 8), replace=False) for a in ind}
    cash_biz = set(rng.choice(biz, size=max(3, n_business // 8), replace=False))
    for a in ind:
        salary = acc[a]["expected_monthly"]
        for m in range(math.ceil(days / 30)):
            b.add(b.t(m * 30 + 0, m * 30 + 2), employer[a], a, salary * rng.uniform(0.98, 1.02), "ach")
            if rng.uniform() < 0.7:
                b.add(b.t(m * 30 + 1, m * 30 + 5), a, rng.choice(ind), salary * rng.uniform(0.25, 0.4), "ach")  # rent
        for _ in range(rng.poisson(days / 3)):
            b.add(b.t(), a, rng.choice(mer), rng.lognormal(3.5, 0.9), "card")
        for _ in range(rng.poisson(days / 12)):
            b.add(b.t(), a, rng.choice(friends[a]), rng.lognormal(4, 1.0), "p2p")
        if rng.uniform() < 0.15:
            b.add(b.t(), "CASH", a, rng.uniform(100, 2500), "cash_deposit")
    for a in biz:
        for _ in range(rng.poisson(days / 4)):
            b.add(b.t(), a, rng.choice(biz + ext[:20]), rng.lognormal(8, 1.2), rng.choice(["wire", "ach"]),
                  cross=rng.uniform() < 0.1)
        if a in cash_biz:   # hard negative for structuring: large, irregular, frequent cash
            for _ in range(rng.poisson(days / 2)):
                b.add(b.t(), "CASH", a, rng.lognormal(8.3, 0.7), "cash_deposit")
    for m in mer:
        for _ in range(rng.poisson(days / 5)):
            b.add(b.t(), m, rng.choice(biz), rng.lognormal(9, 0.8), "ach")

    # ---------------- typologies
    pool = list(rng.permutation(ind))
    n_typ = max(4, int(typology_rate * n_individuals))
    per = n_typ // len(TYPOLOGIES)

    def take(k):
        return [pool.pop() for _ in range(k)]

    def tag(accts, typ, new_account=True):
        for x in accts:
            acc[x]["typology"] = typ
            if new_account and rng.uniform() < 0.6:
                acc[x]["age_days"] = int(rng.integers(10, 120))

    for _ in range(per):            # structuring
        (s,) = take(1)
        tag([s], "structuring", new_account=False)
        start = rng.uniform(0, days - 10)
        for _ in range(rng.integers(3, 7)):
            b.add(b.t(start, start + 7), "CASH", s, rng.uniform(8000, 9900), "cash_deposit", typ="structuring")
        b.add(b.t(start + 7, start + 9), s, rng.choice(ext), rng.uniform(25_000, 45_000), "wire", cross=True, typ="structuring")
    for _ in range(per):            # fan-in mule
        (mule,) = take(1)
        tag([mule], "fan_in_mule")
        start = rng.uniform(0, days - 6)
        senders = rng.choice(ind, size=rng.integers(10, 26), replace=False)
        total = 0.0
        for snd in senders:
            amt = rng.uniform(200, 1500)
            total += amt
            b.add(b.t(start, start + 3), snd, mule, amt, "p2p", typ="fan_in_mule")
        dests = rng.choice(ext, size=rng.integers(1, 3), replace=False)
        for d in dests:
            b.add(b.t(start + 3, start + 5), mule, d, total * rng.uniform(0.86, 0.95) / len(dests), "wire", cross=True, typ="fan_in_mule")
    for _ in range(per):            # fan-out
        (hub,) = take(1)
        tag([hub], "fan_out")
        start = rng.uniform(0, days - 5)
        recips = rng.choice(ind, size=rng.integers(10, 21), replace=False)
        amounts = rng.uniform(500, 3000, size=len(recips))
        b.add(b.t(start, start + 0.5), rng.choice(ext), hub, amounts.sum() * rng.uniform(1.0, 1.05), "wire", cross=True, typ="fan_out")
        for r, amt in zip(recips, amounts):
            b.add(b.t(start + 0.5, start + 3), hub, r, amt, rng.choice(["p2p", "ach"]), typ="fan_out")
    for _ in range(max(1, per // 3)):   # cycles (each uses 3-5 accounts)
        ring = take(int(rng.integers(3, 6)))
        tag(ring, "cycle")
        for _rep in range(int(rng.integers(2, 4))):
            t0 = rng.uniform(0, days - 6)
            amt = rng.uniform(20_000, 60_000)
            for k in range(len(ring)):
                b.add(int((t0 + k * rng.uniform(0.2, 1.0)) * DAY), ring[k], ring[(k + 1) % len(ring)], amt, "wire", typ="cycle")
                amt *= rng.uniform(0.95, 0.99)

    accounts = pd.DataFrame([{"account_id": a, **v} for a, v in acc.items()])
    accounts["label"] = accounts.typology.notna().astype(int)
    txns = pd.DataFrame(b.rows, columns=["ts", "src", "dst", "amount", "channel", "cross_border", "typology"])
    txns = txns[txns.src != txns.dst].sort_values("ts").reset_index(drop=True)
    txns.insert(0, "txn_id", [f"T{seed:02d}{i:07d}" for i in range(len(txns))])
    return World(accounts, txns, days, {"seed": seed, "typology_counts": accounts.typology.value_counts().to_dict()})
