# aml-graph-investigator

**Anti-money-laundering on transaction graphs, from detection to an auditable SAR draft.**
The project has four parts:
- **Detection:** a temporal, directional, edge-aware GNN written in plain PyTorch, benchmarked against rules and gradient boosting on an *unseen* bank.
- **Typology detectors:** they return the exact transactions behind each alert.
- **Investigation:** a LangGraph investigator that drafts a SAR narrative (template, local Qwen2.5 or Claude).
- **Verification:** the narrative is tied out to the ledger number by number, and the cited evidence is proven *necessary* by counterfactual removal.

```
 simulator (benign + hard negatives + 4 typologies)
        │
        ├─► typology detectors ──► evidence txns ─┐
        ├─► behavioural features ─► GBDT baseline │
        └─► GraphTensors ─► TemporalGNN ─► scores ─► alerts @ investigator capacity
                                                  │
     LangGraph investigator:  triage ─► gather ─► draft ─► audit ──(fail)──► draft
                                                    │        │
                                                    │   tie-out every amount/date/count/id to a ledger Fact
                                                    ▼
                                   counterfactual (remove evidence → detector silent? score drops?)
                                                    ▼
                                   disposition ─► human decision (POST /v1/cases/{id}/decision)
```

## What is hard here, and how it is handled

| Problem | Approach | Code |
|---|---|---|
| Labels are scarce and confidential | Simulator with FATF/FinCEN typologies: structuring under the $10k CTR line, fan-in mule with ≥85% forwarded in 48h, fan-out, decaying cycles. Also *hard benign negatives*: payroll fan-out, merchant fan-in, cash-intensive businesses | [data/simulator.py](src/amlgraph/data/simulator.py) |
| Laundering is about direction and timing | Separate in/out message passing; mean+max aggregation; edge features (log amount, channel, cross-border, near-CTR flag); Time2Vec of time relative to the node's other transactions | [models/tgnn.py](src/amlgraph/models/tgnn.py) |
| ~1% positives | Focal loss; metrics at investigator capacity (precision/recall@k, PR-AUC) | [models/train.py](src/amlgraph/models/train.py) |
| Overfitting to one bank | **Inductive evaluation**: train on world A, evaluate on world B (different seed, accounts, topology) | `run()` |
| Alerts need evidence | Detectors return transactions; cycle detector checks every rotation for a time-respecting path | [detect/typologies.py](src/amlgraph/detect/typologies.py) |
| GNNs are opaque | Gradient w.r.t. a per-edge mask ranks transactions; occlusion verifies them | [investigate/explain.py](src/amlgraph/investigate/explain.py) |
| LLM narratives hallucinate | Three-layer audit. (1) Every amount, date (ISO or prose), count and account id must tie out to a ledger `Fact`, and any other number is rejected. (2) A lexicon guard blocks evidence the bank does not hold (e-mail, IP, device) and legal conclusions. (3) Sentence-level NLI grounding with DeBERTa-v3. Failures loop back with the audit errors as repair instructions, then fall back to the template | [investigate/narrative.py](src/amlgraph/investigate/narrative.py) |

## Results

Setup:
- **Training:** simulated bank A (2,690 accounts, 75k transactions, 54 laundering accounts across 4 typologies).
- **Testing:** two *unseen* banks, B (seed 2) and C (seed 3), each with 2,650 scored accounts, 51 positives (1.9%) and different rings.
- **Selected GNN:** the KYC-only variant, chosen on world-A validation. It sees no hand-crafted behavioural features and learns behaviour from the edges.
- **Reproduce:** `make train && make evaluate`. Results are in `artifacts/model/evaluation.json`.

**Ranking quality and recall at an alert budget of 2% of accounts (53 alerts, ≈ number of true positives)**

| Model | PR-AUC (B / C) | Recall@2% (B / C) | Precision@2% (B / C) | Mule recall@2% (B / C) |
|---|---|---|---|---|
| Typology rules | 0.248 / 0.198 | 0.980 / 0.863 | 0.943 / 0.830 | 0.92 / 0.83 |
| GBDT, behavioural features | 0.973 / 0.953 | 0.941 / 0.922 | 0.906 / 0.887 | 0.75 / 0.67 |
| **Temporal GNN (KYC + edges)** | **0.995 / 0.989** | **0.980 / 0.980** | **0.943 / 0.943** | **1.00 / 1.00** |

At 4% capacity the GNN reaches recall 1.000 on both worlds. Rules plateau at 0.863 on world C because cycles are missed, and GBDT at 0.941 because mules are missed.

What the numbers say:
- **Rules have recall but no ranking.** Their scores are coarse counts, so many accounts tie. PR-AUC of 0.2 means an analyst working the queue top-down wades through false positives, and recall swings by 12 points between worlds.
- **The GNN generalises across banks.** It loses only 0.006 PR-AUC from B to C, against 0.020 for GBDT, and is the only model that finds every fan-in mule. Mules look ordinary in aggregate statistics; their signal is the *timing and direction* of inflow→outflow, which is exactly what the temporal, directional message passing encodes.
- **Honest weakness:** at a 1% budget the GNN ranks cycle participants below mules and fan-out hubs (cycle recall@1% = 0). Cycles are only identified once the budget reaches 2%, where cycle recall is 0.93. The cycle detector finds ring accounts directly (18/18 on world A), which is why detectors run alongside the model rather than being replaced by it.
- **The simulator is easier than real data.** World-A validation PR-AUC is 1.0. Real AML labels are noisy and delayed, so treat these numbers as a demonstration of method and evaluation design, not as expected production performance. A real deployment would start from IBM AMLworld-scale data.

### Can a small local LLM write the SAR narrative? (`make narrative-eval`)

Setup:
- 8 alerts on unseen world B, 2 per typology.
- Each drafter gets 2 attempts. The second attempt receives the audit errors as repair instructions.
- If both attempts fail, the case falls back to the deterministic template.

| Drafter | First draft passes | Passes within 2 drafts | Template fallback | Rejections by audit layer |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0/8 | 0/8 | 8/8 | lexicon 30 · untraceable number 10 · date 3 · NLI 0 |
| Qwen2.5-1.5B-Instruct | 0/8 | 0/8 | 8/8 | lexicon 22 · untraceable number 20 · amount 3 · **NLI 7** |

Neither model produced a single fileable narrative. Every case was still filed correctly, because the template is the floor, not the LLM. The failure profile changes with scale:
- **0.5B** fails the cheap checks: invented e-mail addresses, "verified legitimate", and legal conclusions.
- **1.5B** gets past those checks 7 times, but then states things the fact sheet does not entail. Only the NLI grounding layer catches these.

In both cases the drafter is a liability without the auditor. Moving to a larger model (Claude via `AML_DRAFTER=claude`) changes the pass rate, not the need for the audit.

## Quickstart

```bash
make dev && make hooks
make simulate                 # synthetic bank -> artifacts/world
make train                    # rules vs GBDT vs TGNN (KYC-only / hybrid), inductive eval
aml investigate <ACCOUNT_ID> --drafter template   # or hf | claude
make serve
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/simulate` | Generate a world |
| GET | `/v1/alerts` | Ranked alerts at capacity |
| POST | `/v1/cases/{account}/investigate` | Run the LangGraph investigator |
| GET | `/v1/cases/{case_id}` | Case file: hits, facts, narrative, audit, counterfactual, trace |
| POST | `/v1/cases/{case_id}/decision` | Human disposition (file SAR / close) |
| GET | `/metrics` | Prometheus: cases by recommendation, rejected drafts, latency |

See [docs/typologies.md](docs/typologies.md), the typology field guide. For each pattern it gives the red flag, simulator parameters, hard negatives, detector logic, what the GNN must learn, and per-typology results.

## Engineering

- **Tests:** a single flat `tests/` directory. Categories come from markers, not folders: `slow` is applied automatically by `conftest.py` to any test that needs the trained-GNN fixture, and `model` covers the Hugging Face tests.
  - `make test`: fast suite, 15 tests in about 30 s.
  - `make test-slow`: adds the investigator and API tests that train a GNN.
  - `make test-models`: adds the Qwen drafters and NLI grounding.
- **pre-commit** (`make hooks`): ruff, YAML/whitespace checks, a 2 MB file limit that keeps weights and ledgers out of git, and the fast suite on every commit. CI runs the same hooks first, then the slow suite, then model tests on `main` only.
- **Compose:** a one-shot `trainer` service builds the model if it is missing (train + evaluate); the API starts only after it completes successfully. Prometheus is included.
- ADRs: [docs/adr/](docs/adr/)
  1. pure-PyTorch temporal GNN
  2. detectors as evidence
  3. narrative ledger tie-out
  4. saliency plus occlusion

Stack: Python 3.12, PyTorch, scikit-learn, NetworkX, LangGraph, Hugging Face Transformers, Anthropic SDK (optional), FastAPI.

*All data is simulated.*
