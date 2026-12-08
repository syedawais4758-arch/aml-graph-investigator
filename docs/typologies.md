# Typology field guide

For each laundering pattern the system models, this guide gives:
- the real-world red flag;
- how the simulator injects it;
- the benign behaviour that imitates it (the hard negative);
- how the rule detector finds it;
- what the GNN has to learn.

The parameters are taken from [simulator.py](../src/amlgraph/data/simulator.py) and [typologies.py](../src/amlgraph/detect/typologies.py).

| | Structuring | Fan-in mule | Fan-out (dispersal) | Cycle (round-tripping) |
|---|---|---|---|---|
| **Red flag** (FinCEN / FATF) | Cash deposits kept under the $10,000 CTR threshold to avoid a Currency Transaction Report (31 U.S.C. 5324) | Many unrelated payers; funds forwarded abroad within hours or days | One large inflow split across many recipients | Funds return to the originator through intermediaries |
| **Injected as** | 3–6 cash deposits of $8,000–9,900 within 7 days, then a $25k–45k cross-border wire | 10–25 senders × $200–1,500 over ~3 days; 86–95% wired out within 2 days to 1–2 external accounts | $500–3,000 to each of 10–20 recipients after a matching cross-border inbound | A ring of 3–5 accounts, $20k–60k per lap, decaying 1–5% per hop, 2–3 laps |
| **Account profile** | Established account (structurers use their own) | 60% newly opened (10–120 days) | 60% newly opened | 60% newly opened |
| **Hard negative** | Cash-intensive businesses: frequent, large, *irregular* cash (log-normal amounts, not clustered under the line) | Merchants: massive legitimate fan-in, but no rapid forwarding | Employers: payroll fan-out, but monthly, regular and to the same people | (none built in; cycles are rare in benign retail flows) |
| **Rule detector** | ≥ 3 deposits in [$8,000, $10,000) within 7 days, summing over $10,000 | ≥ 8 distinct senders in 3 days, and outflow / inflow ≥ the forward ratio within 2 days | ≥ 8 distinct recipients in 3 days, preceded by an inbound within 2 days | Directed cycles ≤ 5 hops over transfers ≥ $5,000 that are time-respecting from *some* rotation, each hop within 7 days |
| **What the GNN must learn** | Amount clustering just below the threshold (near-CTR edge flag) together with a cash channel and a following wire | Direction and timing: inbound from many → outbound to few, shortly after. Aggregates over a month look like an ordinary account | Out-degree burst relative to the node's own history | Structural: the node's money comes back. Seeing a cycle close needs ≥ 3 hops of message passing, and the model has 2 layers. This is why GNN cycle recall lags (0.93) and why the cycle detector stays in the loop |
| **Results (unseen banks, 2% capacity)** | Rules 1.00, GBDT 1.00, GNN 1.00 | Rules 0.92/0.83, GBDT 0.75/0.67, **GNN 1.00/1.00** | All models 1.00 | Rules 1.00/0.67, GBDT 1.00, GNN 0.93 |

## Why the hard negatives matter

A rule that fires on "many inbound senders" alerts on every merchant. A rule that fires on "cash deposits" alerts on every restaurant. Without these accounts the simulator would reward exactly the naive rules a real bank has already tuned out.

The hard negatives are what make the rules' PR-AUC as low as 0.2–0.25. The rules have recall but no ranking, and they force the learned models to use context:
- *who* the counterparties are;
- *how fast* money moves on;
- *how regular* the pattern is.

## Why the evidence must be necessary

For every alert, the investigator removes the transactions it cites as evidence, then re-runs the detector and the GNN. A hit counts as explained only if two things happen:
- the detector goes silent for the subject;
- the model score drops.

For example, mule `I00035` scored 0.934 with its evidence and 0.194 without it. Only explained hits support a filing recommendation. This keeps a SAR narrative focused on the transactions that actually create the suspicion, rather than on everything the account ever did.
