# ADR 0003 - Every SAR narrative is tied out to the ledger

**Status:** accepted

## Decision
The investigator (LangGraph: triage → gather → draft → audit → counterfactual → disposition) builds
a list of `Fact`s from the ledger. Drafters (template, local Qwen, or Claude) may only state those
facts. The auditor extracts every amount, date, count and account id from the draft and ties each
one out to a fact; any untraceable number blocks filing. A counterfactual step removes the cited
evidence transactions and re-runs the typology detectors and the GNN: the evidence is *necessary* if
the detector goes silent for the subject and the score drops. Hits whose evidence is not necessary
are routed to review rather than a filing recommendation.

## Amendment: numbers are not the only hallucination

During evaluation a Qwen2.5-0.5B draft *passed* the numeric tie-out while stating that "the sender's
email address was verified to be legitimate". The system holds no e-mail data, and nothing was
verified. It also gave a date in prose form ("September 9, 2026") that the ISO-only date regex
never checked. The audit is now three layers, cheapest first:

1. **Deterministic tie-out.** Amounts, ISO *and prose* dates, account ids and counts must match
   facts. Any other number left in the text is untraceable and rejects the draft.
2. **Lexicon guard.** It rejects data types this system never has evidence for (e-mail, IP,
   device, credentials, crypto wallets, identity verification) and legal conclusions a SAR
   narrative must not assert ("fraudulent", "criminal", "laundered").
3. **Sentence-level NLI grounding** (model drafts only). Each sentence must be entailed by the
   fact sheet plus the template narrative, using `cross-encoder/nli-deberta-v3-xsmall`. This is
   the same verifier family as the clinical summary safety layer.

Retries are *repairs*: the audit errors are fed back to the drafter. Without that, greedy
decoding reproduces the identical rejected draft.

## Consequences
A hallucinated amount cannot reach a filed SAR. Final disposition always requires a human decision
via `POST /v1/cases/{id}/decision`.
