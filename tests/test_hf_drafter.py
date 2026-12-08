import pytest

pytestmark = pytest.mark.model


def test_hf_drafter_output_is_audited(world):
    from amlgraph.detect.typologies import structuring
    from amlgraph.investigate.narrative import HFNarrativeDrafter, audit_narrative, facts_for_hit

    hit = structuring(world.txns)[0]
    kyc = world.accounts.set_index("account_id").loc[hit.account].to_dict()
    facts = facts_for_hit(hit, world.txns, kyc)
    text = HFNarrativeDrafter().draft(hit.account, kyc, "structuring", facts)
    assert isinstance(text, str) and len(text) > 40
    assert isinstance(audit_narrative(text, facts, {hit.account}), list)   # pass or fail, never trusted blindly


def test_nli_grounding_rejects_the_observed_qwen_fabrication(world):
    from amlgraph.detect.typologies import structuring
    from amlgraph.investigate.narrative import NLIGrounding, facts_for_hit, template_narrative

    hit = structuring(world.txns)[0]
    row = world.accounts.set_index("account_id").loc[hit.account]
    kyc = {"kind": row.kind, "age_days": int(row.age_days), "expected_monthly": float(row.expected_monthly)}
    facts = facts_for_hit(hit, world.txns, kyc)
    ref = template_narrative(hit.account, kyc, "structuring", facts)
    g = NLIGrounding().with_context(ref)
    assert g(ref, facts) == []                                         # the reference itself is grounded
    bad = "The account holder used a foreign passport to open three new accounts at another bank."
    assert g(bad, facts)
