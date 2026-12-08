"""aml - simulate networks, train/evaluate models, investigate alerts."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def simulate(seed: int = 1, n_individuals: int = 2500, out: str = "artifacts/world"):

    from .data.simulator import simulate as sim

    w = sim(n_individuals=n_individuals, seed=seed)
    Path(out).mkdir(parents=True, exist_ok=True)
    w.accounts.to_parquet(f"{out}/accounts.parquet")
    w.txns.to_parquet(f"{out}/transactions.parquet")
    typer.echo(json.dumps({"accounts": len(w.accounts), "transactions": len(w.txns), **w.meta}, default=str))


@app.command()
def train(out: str = "artifacts/model", n_individuals: int = 2500, epochs: int = 300):
    """Rules vs GBDT vs temporal GNN vs hybrid; train on world A, test on unseen world B."""
    from .models.train import run

    rep = run(out=out, n_individuals=n_individuals, epochs=epochs)
    typer.echo(json.dumps(rep["results"], indent=2))


@app.command()
def evaluate(model_dir: str = "artifacts/model", n_individuals: int = 2500):
    """Saved GNN vs rules vs GBDT on unseen worlds (seeds 2 and 3) at 1/2/4% alert capacity."""
    from .models.train import evaluate as run_eval

    typer.echo(json.dumps(run_eval(model_dir, n_individuals), indent=2))


@app.command()
def investigate(account: str, seed: int = 2, drafter: str = "template", model_dir: str = "artifacts/model"):
    from .data.simulator import simulate as sim
    from .investigate.agent import Investigator
    from .models.train import load_model

    model, std, behav = load_model(model_dir)
    d = None
    if drafter == "hf":
        from .investigate.narrative import HFNarrativeDrafter

        d = HFNarrativeDrafter()
    elif drafter == "claude":
        from .investigate.narrative import ClaudeNarrativeDrafter

        d = ClaudeNarrativeDrafter()
    case = Investigator(sim(seed=seed), model, std, behav, drafter=d).investigate(account)
    typer.echo(json.dumps(asdict(case), indent=2, default=str))


@app.command("narrative-eval")
def narrative_eval(drafters: str = "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct", per_typology: int = 2,
                   seed: int = 2, model_dir: str = "artifacts/model", out: str = "artifacts/narrative_eval.json"):
    """How often does each LLM drafter produce a fileable SAR narrative, before and after audit-guided repair?"""
    import re
    from collections import Counter

    from .data.simulator import simulate as sim
    from .investigate.agent import Investigator
    from .investigate.narrative import HFNarrativeDrafter
    from .models.train import load_model

    model, std, behav = load_model(model_dir)
    world = sim(seed=seed)
    a = world.accounts
    accounts = [x for t in ("structuring", "fan_in_mule", "fan_out", "cycle")
                for x in a[a.typology == t].account_id.head(per_typology)]
    report = {}
    for name in drafters.split(","):
        inv = Investigator(world, model, std, behav, drafter=HFNarrativeDrafter(name), max_drafts=2)
        first_ok = final_llm = 0
        cats: Counter = Counter()
        for acct in accounts:
            c = inv.investigate(acct)
            audits = [t for t in c.trace if t["step"] == "audit"]
            first_ok += bool(audits and audits[0]["ok"])
            final_llm += c.drafter != "template"
            for t in audits:
                for e in t["errors"]:
                    cats[re.split(r"[ :'(]", e, maxsplit=1)[0] if not e.startswith("unsupported") else "unsupported"] += 1
        n = len(accounts)
        report[name] = {"cases": n, "first_draft_pass": first_ok / n, "pass_within_2_drafts": final_llm / n,
                        "template_fallback": 1 - final_llm / n, "error_categories": dict(cats.most_common())}
        typer.echo(json.dumps({name: report[name]}))
    Path(out).write_text(json.dumps(report, indent=2))


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run("amlgraph.api.main:app", host=host, port=port)


if __name__ == "__main__":
    app()
