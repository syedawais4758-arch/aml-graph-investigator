# ADR 0002 - Typology detectors produce evidence, not only scores

**Status:** accepted

## Decision
Structuring, fan-in-forward (mule), fan-out and temporal-cycle detectors return the exact transactions
that satisfy the pattern. These become citeable facts for the SAR narrative and features/priors for
triage. The cycle detector checks every rotation of a candidate cycle for a time-respecting path
(found 5/18 ring accounts before, 18/18 after).
