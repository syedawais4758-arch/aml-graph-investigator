from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from ..data.simulator import simulate
from ..investigate.agent import Investigator, alerts

MODEL_DIR = os.getenv("AML_MODEL_DIR", "artifacts/model")
DRAFTER = os.getenv("AML_DRAFTER", "template")      # template | hf | claude

CASES = Counter("aml_cases_total", "Investigations run", ["recommendation"])
AUDIT_REJECTS = Counter("aml_narrative_drafts_rejected_total", "Drafts rejected by ledger tie-out audit")
LAT = Histogram("aml_investigation_seconds", "Investigation latency")

app = FastAPI(title="AML Graph Investigator", version="1.0.0",
              description="Temporal-GNN alerting + evidence-grounded SAR drafting with ledger tie-out and counterfactual checks.")
_state: dict = {"cases": {}}
_lock = threading.Lock()


def _drafter():
    if DRAFTER == "hf":
        from ..investigate.narrative import HFNarrativeDrafter

        return HFNarrativeDrafter(os.getenv("AML_HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    if DRAFTER == "claude":
        from ..investigate.narrative import ClaudeNarrativeDrafter

        return ClaudeNarrativeDrafter()
    return None


def _load(seed: int = 2, n_individuals: int = 2500) -> Investigator:
    world = simulate(n_individuals=n_individuals, seed=seed)
    model = std = None
    behav = False
    if os.path.exists(os.path.join(MODEL_DIR, "tgnn.pt")):
        from ..models.train import load_model

        model, std, behav = load_model(MODEL_DIR)
    return Investigator(world, model, std, behav, drafter=_drafter())


def investigator() -> Investigator:
    with _lock:
        if "inv" not in _state:
            _state["inv"] = _load()
        return _state["inv"]


def set_investigator(inv: Investigator) -> None:
    _state["inv"] = inv
    _state["cases"] = {}


class SimulateRequest(BaseModel):
    seed: int = 2
    n_individuals: int = Field(2500, ge=200, le=50_000)


class Decision(BaseModel):
    analyst: str = Field(..., min_length=2)
    action: str = Field(..., pattern="^(file_sar|close|escalate)$")
    rationale: str = Field(..., min_length=5)


@app.get("/health")
def health():
    inv = _state.get("inv")
    return {"status": "ok", "world_loaded": inv is not None, "model_loaded": bool(inv and inv.model is not None)}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/simulate")
def resimulate(req: SimulateRequest):
    inv = _load(req.seed, req.n_individuals)
    set_investigator(inv)
    return {"accounts": len(inv.world.accounts), "transactions": len(inv.world.txns), **inv.world.meta}


@app.get("/v1/alerts")
def get_alerts(capacity: int = 25):
    inv = investigator()
    if inv.model is None:
        raise HTTPException(503, "no trained model; run `aml train`")
    import torch

    with torch.no_grad():
        s = torch.sigmoid(inv.model(inv.std(inv.g.x), inv.g.src, inv.g.dst, inv.g.edge_attr, inv.g.edge_ts)).numpy()
    scored = pd.Series(s, index=inv.g.node_ids)[inv.g.scored.numpy()]
    return alerts(inv.world, scored, capacity).to_dict(orient="records")


@app.post("/v1/cases/{account}/investigate")
def investigate(account: str):
    inv = investigator()
    if account not in inv.kyc.index:
        raise HTTPException(404, "unknown account")
    t0 = time.perf_counter()
    case = inv.investigate(account)
    LAT.observe(time.perf_counter() - t0)
    CASES.labels(case.recommendation).inc()
    AUDIT_REJECTS.inc(case.drafts_rejected)
    _state["cases"][case.case_id] = case
    return asdict(case)


@app.get("/v1/cases/{case_id}")
def get_case(case_id: str):
    case = _state["cases"].get(case_id)
    if not case:
        raise HTTPException(404, "unknown case")
    return asdict(case)


@app.post("/v1/cases/{case_id}/decision")
def decide(case_id: str, d: Decision):
    case = _state["cases"].get(case_id)
    if not case:
        raise HTTPException(404, "unknown case")
    if case.decision:
        raise HTTPException(409, "case already decided")
    if d.action == "file_sar" and case.audit_errors:
        raise HTTPException(422, "cannot file: narrative failed ledger tie-out audit")
    case.decision = {**d.model_dump(), "ts": time.time()}
    return asdict(case)
