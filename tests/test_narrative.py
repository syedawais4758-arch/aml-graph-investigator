from amlgraph.detect.typologies import structuring
from amlgraph.investigate.narrative import Fact, audit_narrative, facts_for_hit, template_narrative, tie_out_facts


def _facts(world):
    hit = structuring(world.txns)[0]
    kyc = world.accounts.set_index("account_id").loc[hit.account].to_dict()
    return hit, kyc, facts_for_hit(hit, world.txns, kyc)


def test_facts_tie_out(world):
    _, _, facts = _facts(world)
    assert tie_out_facts(facts, world.txns) == []
    bad = [Fact(f.name, (f.value + 1) if f.kind == "amount" else f.value, f.kind, f.txn_ids, f.agg) for f in facts]
    assert any("ledger gives" in e for e in tie_out_facts(bad, world.txns))


def test_template_passes_audit(world):
    hit, kyc, facts = _facts(world)
    text = template_narrative(hit.account, kyc, "structuring", facts)
    assert audit_narrative(text, facts, {hit.account}, kyc=kyc) == []


def test_audit_catches_hallucinated_figures(world):
    hit, kyc, facts = _facts(world)
    text = template_narrative(hit.account, kyc, "structuring", facts) + " The subject also sent $123,456.78 to I99999 on 2026-12-31 via 7 transfers."
    errs = audit_narrative(text, facts, {hit.account}, kyc=kyc)
    assert len(errs) == 4


def test_template_passes_hardened_audit_for_every_typology(world):
    from amlgraph.detect.typologies import run_all

    kyc_all = world.accounts.set_index("account_id")
    seen = set()
    for hit in run_all(world.txns):
        if hit.typology in seen:
            continue
        seen.add(hit.typology)
        kyc = kyc_all.loc[hit.account].to_dict()
        kyc = {"kind": kyc["kind"], "age_days": int(kyc["age_days"]), "expected_monthly": float(kyc["expected_monthly"])}
        facts = facts_for_hit(hit, world.txns, kyc)
        text = template_narrative(hit.account, kyc, hit.typology, facts)
        assert audit_narrative(text, facts, {hit.account}, kyc=kyc) == [], hit.typology
    assert len(seen) >= 3


def test_audit_catches_prose_dates_stray_numbers_and_unsupported_content(world):
    hit, kyc, facts = _facts(world)
    base = template_narrative(hit.account, kyc, "structuring", facts)
    errs = audit_narrative(base + " Activity began on September 9, 2026.", facts, {hit.account}, kyc=kyc)
    assert any("2026-09-09" in e for e in errs) or any("September 9" in e for e in errs)
    errs = audit_narrative(base + " Roughly 37 percent of funds moved overseas.", facts, {hit.account}, kyc=kyc)
    assert any("37" in e for e in errs)
    errs = audit_narrative("The sender's email address was verified to be legitimate.", facts, {hit.account})
    assert len(errs) >= 2                                # e-mail + verified/legitimate


def test_grounding_hook_runs_only_after_deterministic_checks(world):
    hit, kyc, facts = _facts(world)
    calls = []

    def g(text, facts):
        calls.append(text)
        return ["not entailed"]

    base = template_narrative(hit.account, kyc, "structuring", facts)
    assert audit_narrative(base, facts, {hit.account}, kyc=kyc, grounding=g) == ["not entailed"]
    audit_narrative(base + " $1.00", facts, {hit.account}, kyc=kyc, grounding=g)
    assert len(calls) == 1
