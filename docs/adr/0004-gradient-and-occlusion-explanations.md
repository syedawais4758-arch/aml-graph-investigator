# ADR 0004 - Edge saliency plus occlusion for GNN explanations

**Status:** accepted

## Decision
Explain a node's score with the gradient of its logit w.r.t. a per-edge mask (one backward pass),
then confirm the top edges by occlusion (drop and re-score). Saliency ranks; occlusion verifies.
Only edges whose removal lowers the score are presented to the investigator.
