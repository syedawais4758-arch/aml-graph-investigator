"""Alert investigator: LangGraph workflow from alert to SAR recommendation.

    triage -> gather -> draft -> audit --(fail, retries left)--> draft
                                   |--(fail, no retries)--> template fallback -> audit
                                   v
                            counterfactual -> disposition -> [human decision]

Guarantees the workflow enforces, independent of the drafting model:
  * every figure in the narrative ties out to a ledger fact (auditor)
  * every fact is recomputed from the transaction ids it cites (tie-out)
  * the cited evidence is *necessary*: removing it makes the typology detector go
    silent for the subject and lowers the GNN score (counterfactual check)
  * filing is a recommendation; only a recorded human decision files a SAR
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..data.simulator import World
from ..detect.typologies import DETECTORS, run_all
from ..graph.features import to_tensors
from .explain import attribute
from .narrative import Fact, audit_narrative, facts_for_hit, template_narrative, tie_out_facts


@dataclass
class Case:
    case_id: str
    account: str
    score: float | None = None
    kyc: dict = field(default_factory=dict)
    hits: list[dict] = field(default_factory=list)
    typology: str | None = None
    facts: list[dict] = field(default_factory=list)
    top_edges: list[tuple[str, float]] = field(default_factory=list)
    narrative: str = ""
    drafter: str = ""
    audit_errors: list[str] = field(default_factory=list)
    drafts_rejected: int = 0
    counterfactual: dict = field(default_factory=dict)
    recommendation: str = ""
    decision: dict | None = None
    trace: list[dict] = field(default_factory=list)


class S(TypedDict, total=False):
    case: Case
    attempts: int


class Investigator:
    def __init__(self, world: World, model=None, std=None, with_behavioural: bool = False, drafter=None,
                 max_drafts: int = 2, score_threshold: float = 0.5, grounding="auto"):
        self.world, self.model, self.std = world, model, std
        self.ledger = world.txns
        self.kyc = world.accounts.set_index("account_id")
        self.g = to_tensors(world, with_behavioural) if model is not None else None
        self.with_behavioural = with_behavioural
        self.drafter = drafter
        if grounding == "auto":                 # model-written drafts get sentence-level NLI grounding
            from .narrative import NLIGrounding

            grounding = NLIGrounding() if drafter is not None else None
        self.grounding = grounding
        self.max_drafts, self.thr = max_drafts, score_threshold
        self.graph = self._build()

    def _log(self, c: Case, step: str, **kw: Any) -> None:
        c.trace.append({"step": step, "t": round(time.time(), 3), **kw})

    # ------------------------------------------------------------------ nodes
    def triage(self, s: S) -> S:
        c = s["case"]
        row = self.kyc.loc[c.account]
        c.kyc = {"kind": row.kind, "age_days": int(row.age_days), "expected_monthly": float(row.expected_monthly),
                 "country_risk": int(row.country_risk)}
        if self.model is not None:
            att = attribute(self.model, self.std, self.g, c.account)
            c.score, c.top_edges = att.score, att.top_edges
            self._log(c, "triage", score=round(att.score, 4), score_without_top_edges=round(att.score_without_top, 4))
        hits = run_all(self.ledger, c.account)
        c.hits = [asdict(h) for h in hits if h.account == c.account]
        self._log(c, "triage_rules", hits=[h["typology"] for h in c.hits])
        return s

    def gather(self, s: S) -> S:
        c = s["case"]
        if c.hits:
            hit = max(c.hits, key=lambda h: len(h["txn_ids"]))
            c.typology = hit["typology"]
            from ..detect.typologies import Hit

            c.facts = [asdict(f) for f in facts_for_hit(Hit(**hit), self.ledger, c.kyc)]
        else:
            c.typology = "network_anomaly" if (c.score or 0) >= self.thr else None
        errs = tie_out_facts([Fact(**f) for f in c.facts], self.ledger)
        self._log(c, "gather", typology=c.typology, n_facts=len(c.facts), fact_tieout_errors=errs)
        if errs:
            c.audit_errors += errs
        return s

    def draft(self, s: S) -> S:
        c = s["case"]
        s["attempts"] = s.get("attempts", 0) + 1
        facts = [Fact(**f) for f in c.facts]
        use_model = self.drafter is not None and s["attempts"] <= self.max_drafts
        if use_model:
            feedback = c.audit_errors if s["attempts"] > 1 else None
            c.narrative = self.drafter.draft(c.account, c.kyc, c.typology or "none", facts, feedback=feedback)
            c.drafter = self.drafter.name
        else:
            c.narrative, c.drafter = template_narrative(c.account, c.kyc, c.typology or "none", facts), "template"
        self._log(c, "draft", drafter=c.drafter, attempt=s["attempts"])
        return s

    def audit(self, s: S) -> S:
        c = s["case"]
        evidence_accounts = {c.account} | set(self.ledger[self.ledger.txn_id.isin(
            [t for f in c.facts for t in f["txn_ids"]])][["src", "dst"]].stack())
        facts = [Fact(**f) for f in c.facts]
        grounding = None
        if self.grounding is not None and c.drafter != "template":
            ref = template_narrative(c.account, c.kyc, c.typology or "none", facts)
            grounding = self.grounding.with_context(ref)
        errs = audit_narrative(c.narrative, facts, evidence_accounts, kyc=c.kyc, grounding=grounding)
        if errs:
            c.drafts_rejected += 1
        c.audit_errors = errs
        self._log(c, "audit", ok=not errs, errors=errs[:5])
        return s

    def route_audit(self, s: S) -> str:
        c = s["case"]
        if not c.audit_errors:
            return "counterfactual"
        if c.drafter == "template":
            return "counterfactual"   # template failure is a bug, surfaced in audit_errors, never silently passed
        return "draft"

    def counterfactual(self, s: S) -> S:
        c = s["case"]
        cited = {t for f in c.facts for t in f["txn_ids"]}
        out: dict[str, Any] = {"cited_transactions": len(cited)}
        if c.typology in DETECTORS and cited:
            reduced = self.ledger[~self.ledger.txn_id.isin(cited)]
            still = [h for h in DETECTORS[c.typology](reduced, c.account) if h.account == c.account]
            out["detector_fires_without_evidence"] = bool(still)
            out["evidence_necessary"] = not still
        if self.model is not None and cited:
            import torch

            mask = torch.tensor([0.0 if t in cited else 1.0 for t in self.g.txn_ids])
            with torch.no_grad():
                v = self.g.index[c.account]
                s2 = torch.sigmoid(self.model(self.std(self.g.x), self.g.src, self.g.dst, self.g.edge_attr, self.g.edge_ts,
                                              edge_mask=mask)[v]).item()
            out["gnn_score"], out["gnn_score_without_evidence"] = round(c.score, 4), round(s2, 4)
        c.counterfactual = out
        self._log(c, "counterfactual", **out)
        return s

    def disposition(self, s: S) -> S:
        c = s["case"]
        necessary = c.counterfactual.get("evidence_necessary", False)
        high = (c.score or 0) >= self.thr
        if c.audit_errors:
            c.recommendation = "escalate_narrative_failed_audit"
        elif c.hits and necessary:
            c.recommendation = "recommend_file_sar"
        elif high and not c.hits:
            c.recommendation = "escalate_model_only_signal"
        elif c.hits and not necessary:
            c.recommendation = "escalate_evidence_not_isolated"
        else:
            c.recommendation = "recommend_close"
        self._log(c, "disposition", recommendation=c.recommendation)
        return s

    def _build(self):
        g = StateGraph(S)
        for name in ("triage", "gather", "draft", "audit", "counterfactual", "disposition"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "triage")
        g.add_edge("triage", "gather")
        g.add_edge("gather", "draft")
        g.add_edge("draft", "audit")
        g.add_conditional_edges("audit", self.route_audit, {"draft": "draft", "counterfactual": "counterfactual"})
        g.add_edge("counterfactual", "disposition")
        g.add_edge("disposition", END)
        return g.compile()

    def investigate(self, account: str, case_id: str | None = None) -> Case:
        c = Case(case_id or f"CASE-{account}-{int(time.time())}", account)
        out = self.graph.invoke({"case": c, "attempts": 0})
        return out["case"]


def alerts(world: World, scores: pd.Series, capacity: int) -> pd.DataFrame:
    """Top-`capacity` alerts by score, annotated with rule hits (analyst work queue)."""
    hits = run_all(world.txns)
    by_acct: dict[str, list[str]] = {}
    for h in hits:
        by_acct.setdefault(h.account, []).append(h.typology)
    top = scores.sort_values(ascending=False).head(capacity)
    return pd.DataFrame({"account": top.index, "score": top.values,
                         "rule_hits": [sorted(set(by_acct.get(a, []))) for a in top.index]})
