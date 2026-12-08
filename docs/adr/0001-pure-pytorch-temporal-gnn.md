# ADR 0001 - A pure-PyTorch temporal, directional, edge-aware GNN

**Status:** accepted

## Context
Laundering is a property of *flows*: money in from many, out to few, quickly (mules); amounts just
under the reporting threshold (structuring); funds returning to origin (cycles). Node features
alone (KYC, balances) miss this; static GNNs miss timing; undirected GNNs miss direction.

## Decision
Message passing written directly with `index_add_` / `scatter_reduce` (no PyG / DGL dependency,
so the model runs anywhere torch does). Separate in- and out-neighbourhood aggregations per layer,
edge features = log amount, channel one-hot, cross-border flag, near-CTR-threshold flag, and a
Time2Vec encoding of the timestamp. Focal loss for the ~1 % positive rate.

## Evaluation
*Inductive*: trained on one simulated bank, evaluated on a second bank generated with a different
seed, so the score measures generalisation to unseen accounts and topologies. Baselines: typology
rules, GBDT on hand-crafted behavioural features, GNN with KYC features only. Metrics are
precision/recall at investigator capacity (top-k), which is what an FIU actually works to.
