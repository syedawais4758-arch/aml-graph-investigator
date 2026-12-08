"""Train/evaluate: rules vs gradient boosting vs temporal GNN vs hybrid, inductive across graphs.

Train on simulated world A, select on a node split of A, and report on world B
(different seed: unseen accounts, unseen rings). Metrics reflect how alerts are
actually consumed: analysts work a fixed alert budget, so recall@k and precision@k
at k = 1% of accounts matter more than ROC-AUC.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.simulator import simulate
from ..detect.typologies import rule_scores
from ..graph.features import GraphTensors, behavioural_features, to_tensors
from .tgnn import FocalLoss, TemporalGNN


def ranking_metrics(y: np.ndarray, s: np.ndarray, typ: np.ndarray | None = None, k_frac: float = 0.01) -> dict:
    k = max(1, int(round(k_frac * len(y))))
    top = np.argsort(-s, kind="stable")[:k]
    out = {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
           f"recall@{k}": float(y[top].sum() / max(1, y.sum())), f"precision@{k}": float(y[top].mean()), "k": k}
    if typ is not None:
        out["recall_by_typology"] = {t: float(np.isin(np.flatnonzero(typ == t), top).mean())
                                     for t in sorted(set(typ) - {None, "none"})}
    return out


class Standardizer:
    def fit(self, x: torch.Tensor):
        self.mu, self.sd = x.mean(0), x.std(0).clamp(min=1e-6)
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu) / self.sd


def train_gnn(g: GraphTensors, train_mask: torch.Tensor, val_mask: torch.Tensor, epochs: int = 300, lr: float = 3e-3,
              hidden: int = 64, layers: int = 2, patience: int = 40, seed: int = 0, log=print):
    torch.manual_seed(seed)
    std = Standardizer().fit(g.x[g.scored])
    model = TemporalGNN(g.x.shape[1], g.edge_attr.shape[1], hidden=hidden, layers=layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = FocalLoss()
    x = std(g.x)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        logits = model(x, g.src, g.dst, g.edge_attr, g.edge_ts)
        loss = loss_fn(logits[train_mask], g.y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        model.eval()
        with torch.no_grad():
            s = model(x, g.src, g.dst, g.edge_attr, g.edge_ts)[val_mask].numpy()
        ap = average_precision_score(g.y[val_mask].numpy(), s)
        if ap > best:
            best, best_state, bad = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
        if ep % 25 == 0:
            log(f"epoch {ep:3d} loss {loss.item():.4f} val_pr_auc {ap:.4f}")
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, std, best


@torch.no_grad()
def gnn_scores(model, std, g: GraphTensors) -> np.ndarray:
    return torch.sigmoid(model(std(g.x), g.src, g.dst, g.edge_attr, g.edge_ts)).numpy()


def run(out: str = "artifacts/model", n_individuals: int = 2500, seed_train: int = 1, seed_test: int = 2,
        epochs: int = 300, log=print) -> dict:
    t0 = time.time()
    wa = simulate(n_individuals=n_individuals, seed=seed_train)
    wb = simulate(n_individuals=n_individuals, seed=seed_test)
    log(f"world A: {len(wa.accounts)} accounts {len(wa.txns)} txns {wa.meta['typology_counts']}")
    log(f"world B: {len(wb.accounts)} accounts {len(wb.txns)} txns {wb.meta['typology_counts']}")

    def eval_frame(world, scores: pd.Series) -> dict:
        a = world.accounts.set_index("account_id")
        a = a[a.kind != "merchant"]
        return ranking_metrics(a.label.to_numpy(), scores.reindex(a.index).fillna(0).to_numpy(),
                               a.typology.fillna("none").to_numpy())

    results = {}
    # 1. incumbent rules
    results["rules"] = eval_frame(wb, rule_scores(wb.txns, list(wb.accounts.account_id)))
    # 2. gradient boosting on behavioural features
    fa, fb = behavioural_features(wa), behavioural_features(wb)
    ya = wa.accounts.set_index("account_id").label.reindex(fa.index)
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(fa, ya)
    results["gbdt_behavioural"] = eval_frame(wb, pd.Series(gbm.predict_proba(fb)[:, 1], index=fb.index))

    # 3./4. GNN (KYC-only nodes: must learn behaviour from edges) and hybrid (behavioural node features)
    models = {}
    for name, behav in (("tgnn_kyc_only", False), ("tgnn_hybrid", True)):
        ga, gb = to_tensors(wa, with_behavioural=behav), to_tensors(wb, with_behavioural=behav)
        rng = np.random.default_rng(0)
        idx = np.flatnonzero(ga.scored.numpy())
        rng.shuffle(idx)
        tr, va = torch.zeros_like(ga.scored), torch.zeros_like(ga.scored)
        tr[idx[: int(0.8 * len(idx))]] = True
        va[idx[int(0.8 * len(idx)):]] = True
        log(f"--- {name}")
        model, std, val_ap = train_gnn(ga, tr, va, epochs=epochs, log=log)
        s = gnn_scores(model, std, gb)
        ids = gb.node_ids
        results[name] = eval_frame(wb, pd.Series(s[: len(ids)], index=ids))
        results[name]["val_pr_auc_world_A"] = float(val_ap)
        models[name] = (model, std, behav)

    best = max(("tgnn_kyc_only", "tgnn_hybrid"), key=lambda n: results[n]["pr_auc"])
    model, std, behav = models[best]
    p = Path(out)
    p.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mu": std.mu, "sd": std.sd, "with_behavioural": behav,
                "node_dim": model.inp[0].in_features, "edge_dim": int(gb.edge_attr.shape[1])},
               p / "tgnn.pt")
    report = {"train_world_seed": seed_train, "test_world_seed": seed_test, "accounts": len(wb.accounts),
              "test_positives": int(wb.accounts.label.sum()), "selected_model": best,
              "seconds": round(time.time() - t0, 1), "results": results}
    (p / "report.json").write_text(json.dumps(report, indent=2))
    return report


def load_model(path: str = "artifacts/model"):
    ck = torch.load(Path(path) / "tgnn.pt", weights_only=False)
    m = TemporalGNN(ck["node_dim"], ck["edge_dim"])
    m.load_state_dict(ck["state_dict"])
    std = Standardizer()
    std.mu, std.sd = ck["mu"], ck["sd"]
    return m.eval(), std, ck["with_behavioural"]


def evaluate(model_dir: str = "artifacts/model", n_individuals: int = 2500, seed_train: int = 1,
             test_seeds: tuple[int, ...] = (2, 3), capacities: tuple[float, ...] = (0.01, 0.02, 0.04), log=print) -> dict:
    """Re-score the saved GNN against rules and a GBDT on one or more unseen worlds, at several alert capacities.

    With ~2% positives, k = 1% of accounts caps recall near 0.5 for every model, so capacity is swept.
    """
    model, std, behav = load_model(model_dir)
    wa = simulate(n_individuals=n_individuals, seed=seed_train)
    fa = behavioural_features(wa)
    ya = wa.accounts.set_index("account_id").label.reindex(fa.index)
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(fa, ya)
    out = {}
    for seed in test_seeds:
        w = simulate(n_individuals=n_individuals, seed=seed)
        a = w.accounts.set_index("account_id")
        a = a[a.kind != "merchant"]
        y, typ = a.label.to_numpy(), a.typology.fillna("none").to_numpy()
        fb = behavioural_features(w)
        g = to_tensors(w, with_behavioural=behav)
        scores = {
            "rules": rule_scores(w.txns, list(w.accounts.account_id)),
            "gbdt_behavioural": pd.Series(gbm.predict_proba(fb)[:, 1], index=fb.index),
            "tgnn": pd.Series(gnn_scores(model, std, g)[: len(g.node_ids)], index=g.node_ids),
        }
        res = {}
        for name, s in scores.items():
            sv = s.reindex(a.index).fillna(0).to_numpy()
            res[name] = {f"k={c:.0%}": ranking_metrics(y, sv, typ, k_frac=c) for c in capacities}
        out[f"world_seed_{seed}"] = {"positives": int(y.sum()), "accounts": len(y), "models": res}
        log(f"world {seed}: done")
    (Path(model_dir) / "evaluation.json").write_text(json.dumps(out, indent=2))
    return out
