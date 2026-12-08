from fastapi.testclient import TestClient

from amlgraph.investigate.agent import Investigator


def test_investigate_true_positive(world, trained):
    model, std = trained
    inv = Investigator(world, model, std)
    acct = world.accounts[world.accounts.typology == "structuring"].account_id.iloc[0]
    c = inv.investigate(acct)
    assert c.typology == "structuring" and not c.audit_errors
    assert c.counterfactual["evidence_necessary"] is True
    assert c.counterfactual["gnn_score_without_evidence"] <= c.counterfactual["gnn_score"] + 1e-6
    assert c.recommendation == "recommend_file_sar"
    assert [t["step"] for t in c.trace][:3] == ["triage", "triage_rules", "gather"]


def test_bad_drafter_falls_back_to_template(world, trained):
    class Liar:
        name = "liar"

        def draft(self, *a, **k):
            return "The subject laundered $9,999,999.00 through I00001."

    model, std = trained
    inv = Investigator(world, model, std, drafter=Liar(), max_drafts=2)
    acct = world.accounts[world.accounts.typology == "fan_in_mule"].account_id.iloc[0]
    c = inv.investigate(acct)
    assert c.drafts_rejected == 2 and c.drafter == "template" and not c.audit_errors


def test_benign_account_closed(world, trained):
    model, std = trained
    a = world.accounts
    acct = a[(a.label == 0) & (a.kind == "individual")].account_id.iloc[0]
    c = Investigator(world, model, std).investigate(acct)
    assert c.recommendation in {"recommend_close", "escalate_model_only_signal"}


def test_api_flow(world, trained):
    from amlgraph.api import main

    model, std = trained
    main.set_investigator(Investigator(world, model, std))
    cl = TestClient(main.app)
    al = cl.get("/v1/alerts", params={"capacity": 10}).json()
    assert len(al) == 10 and all(0 <= x["score"] <= 1 for x in al)
    acct = world.accounts[world.accounts.typology == "cycle"].account_id.iloc[0]
    case = cl.post(f"/v1/cases/{acct}/investigate").json()
    d = {"analyst": "aml.analyst", "action": "file_sar", "rationale": "round-tripping confirmed"}
    assert cl.post(f"/v1/cases/{case['case_id']}/decision", json=d).status_code == 200
    assert cl.post(f"/v1/cases/{case['case_id']}/decision", json=d).status_code == 409
    assert cl.post("/v1/cases/NOPE/investigate").status_code == 404
    assert "aml_cases_total" in cl.get("/metrics").text
