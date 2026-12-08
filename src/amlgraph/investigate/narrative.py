"""SAR narrative drafting with a ledger tie-out audit.

Facts are computed from the ledger and carry the transaction ids they were computed
from. A drafter (template, local Hugging Face model, or Claude) turns facts into a
FinCEN-style narrative (who / what / when / where / why / how). The auditor then
extracts every dollar amount, date (ISO or prose), account id and count in the
narrative and requires each to tie out to a fact; any other number left in the text
is untraceable and rejects the draft. Generated text is never trusted for figures.

Numbers are not the only way to hallucinate. Two further layers apply to drafts
written by a model:
  * a lexicon guard for content this system never has evidence for (e-mail, IP,
    device, identity verification ...) and for legal conclusions a SAR narrative
    must not assert ("fraudulent", "laundered");
  * sentence-level NLI grounding (`NLIGrounding`): every sentence must be entailed by
    the fact sheet, using the same DeBERTa-v3 NLI cross-encoder family as the clinical
    summary verifier. A Qwen2.5-0.5B draft that said the "sender's email address was
    verified to be legitimate" passed the numeric audit; this layer exists because of it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from ..data.simulator import DAY

_EPOCH = datetime(2026, 9, 1, tzinfo=UTC)


def fmt_date(ts: int) -> str:
    return datetime.fromtimestamp(_EPOCH.timestamp() + ts, tz=UTC).strftime("%Y-%m-%d")


@dataclass
class Fact:
    name: str
    value: float | str | int
    kind: str                     # amount | count | date | account | ratio
    txn_ids: list[str] = field(default_factory=list)
    agg: str | None = None        # sum | count | nunique_src | nunique_dst | min_ts | max_ts

    def render(self) -> str:
        if self.kind == "amount":
            return f"${self.value:,.2f}"
        if self.kind == "ratio":
            return f"{self.value:.0%}"
        return str(self.value)


def recompute(f: Fact, ledger: pd.DataFrame):
    rows = ledger[ledger.txn_id.isin(f.txn_ids)]
    if f.agg == "sum":
        return round(float(rows.amount.sum()), 2)
    if f.agg == "count":
        return len(rows)
    if f.agg == "nunique_src":
        return int(rows.src.nunique())
    if f.agg == "nunique_dst":
        return int(rows.dst.nunique())
    if f.agg == "min_ts":
        return fmt_date(int(rows.ts.min()))
    if f.agg == "max_ts":
        return fmt_date(int(rows.ts.max()))
    return f.value


def tie_out_facts(facts: list[Fact], ledger: pd.DataFrame) -> list[str]:
    """Every fact must be reproducible from its cited transactions."""
    errors = []
    for f in facts:
        if f.agg is None:
            continue
        missing = set(f.txn_ids) - set(ledger.txn_id)
        if missing:
            errors.append(f"{f.name}: cites unknown transactions {sorted(missing)[:3]}")
            continue
        got = recompute(f, ledger)
        if (isinstance(got, float) and abs(got - float(f.value)) > 0.01) or (not isinstance(got, float) and got != f.value):
            errors.append(f"{f.name}: stated {f.value} but ledger gives {got}")
    return errors


_AMOUNT = re.compile(r"\$\s?([\d,]+(?:\.\d{1,2})?)")
_DATE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")
_ACCT = re.compile(r"\b([IBMX]\d{3,5})\b")
_COUNT = re.compile(r"\b(\d{1,3})\s+(?:separate\s+|distinct\s+|cash\s+)*(deposits|senders|recipients|transfers|transactions|accounts|hops)\b")
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"]
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
_PROSE_DATE_MDY = re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d\d)\b", re.I)
_PROSE_DATE_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON},?\s+(20\d\d)\b", re.I)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
_UNSUPPORTED = re.compile(
    r"\b(e-?mails?|ip address\w*|devices?|phone numbers?|log-?ins?|passwords?|social media|crypto\w*|wallets?|"
    r"verified|legitimate|identity theft|fraudulent|criminal|guilty|laundered)\b", re.I)


def _month_num(tok: str) -> int:
    t = tok.lower().rstrip(".")
    return next(i + 1 for i, m in enumerate(_MONTHS) if m.startswith(t[:3]))


def audit_narrative(text: str, facts: list[Fact], evidence_accounts: set[str], kyc: dict | None = None,
                    grounding=None) -> list[str]:
    """Return every reason the draft cannot be filed (empty list = passes)."""
    amounts = [float(f.value) for f in facts if f.kind == "amount"]
    dates = {str(f.value) for f in facts if f.kind == "date"}
    counts = {int(f.value) for f in facts if f.kind == "count"}
    allowed = {f.render() for f in facts if f.kind == "ratio"}
    allowed |= {str(int(v)) for v in (kyc or {}).values() if isinstance(v, int | float) and float(v).is_integer()}
    errs, spans = [], []

    def take(rx, fn):
        for m in rx.finditer(text):
            spans.append(m.span())
            fn(m)

    def amount(m):
        v = float(m.group(1).replace(",", ""))
        if not any(abs(v - a) <= 1.0 for a in amounts):
            errs.append(f"amount ${m.group(1)} does not tie out to any ledger fact")

    def iso(m):
        if m.group(1) not in dates:
            errs.append(f"date {m.group(1)} is not a ledger fact")

    def prose(order):
        def check(m):
            g = m.groups()
            mon, day = (g[0], g[1]) if order == "mdy" else (g[1], g[0])
            d = f"{g[2]}-{_month_num(mon):02d}-{int(day):02d}"
            if d not in dates:
                errs.append(f"date '{m.group(0)}' ({d}) is not a ledger fact")
        return check

    def acct(m):
        if m.group(1) not in evidence_accounts:
            errs.append(f"account {m.group(1)} is not in the evidence set")

    def count(m):
        if int(m.group(1)) not in counts:
            errs.append(f"count {m.group(1)} does not tie out")

    take(_AMOUNT, amount)
    take(_DATE, iso)
    take(_PROSE_DATE_MDY, prose("mdy"))
    take(_PROSE_DATE_DMY, prose("dmy"))
    take(_ACCT, acct)
    take(_COUNT, count)
    for m in _NUMBER.finditer(text):                       # anything numeric not explained above
        if any(a <= m.start() < b for a, b in spans):
            continue
        tok = m.group(0).rstrip(".,")
        if tok and tok not in allowed:
            errs.append(f"number {tok} cannot be traced to a ledger fact")
    for m in _UNSUPPORTED.finditer(text):
        errs.append(f"unsupported content or legal conclusion: '{m.group(0)}'")
    if grounding is not None and not errs:                 # NLI only when the cheap checks pass
        errs += grounding(text, facts)
    return errs


def fact_sheet(facts: list[Fact]) -> str:
    return " ".join(f"The {f.name.replace('_', ' ')} is {f.render()}." for f in facts)


class NLIGrounding:
    """Every sentence of a model-written narrative must be entailed by the fact sheet + template narrative."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-xsmall", min_entail: float = 0.5):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.min_entail = torch, min_entail
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = lab["entailment"], lab["contradiction"]
        self.premise_extra = ""

    def with_context(self, template_text: str) -> NLIGrounding:
        self.premise_extra = template_text
        return self

    def __call__(self, text: str, facts: list[Fact]) -> list[str]:
        premise = f"{self.premise_extra} {fact_sheet(facts)}".strip()
        sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]
        if not sents:
            return ["narrative has no checkable sentences"]
        enc = self.tok([premise] * len(sents), sents, truncation="only_first", max_length=512, padding=True,
                       return_tensors="pt")
        with self.torch.inference_mode():
            p = self.torch.softmax(self.model(**enc).logits, -1)
        errs = []
        for s, row in zip(sents, p):
            if row[self.i_con] > 0.5:
                errs.append(f"sentence contradicts the facts (p={row[self.i_con]:.2f}): '{s[:120]}'")
            elif row[self.i_ent] < self.min_entail:
                errs.append(f"sentence not supported by the facts (p_entail={row[self.i_ent]:.2f}): '{s[:120]}'")
        return errs


def template_narrative(subject: str, kyc: dict, typology: str, facts: list[Fact]) -> str:
    fx = {f.name: f.render() for f in facts}
    who = (f"Subject account {subject} ({kyc.get('kind')}, opened {kyc.get('age_days')} days before review, "
           f"expected monthly activity {fx.get('expected_monthly', 'n/a')}).")
    body = {
        "structuring": (f"Between {fx.get('first_date')} and {fx.get('last_date')} the subject made {fx.get('deposits')} cash deposits "
                        f"totalling {fx.get('total')}, each below the $10,000 currency transaction reporting threshold "
                        f"(largest {fx.get('max_single')}). Funds were subsequently wired out of the country "
                        f"({fx.get('outbound_total', 'see ledger')})."),
        "fan_in_mule": (f"Between {fx.get('first_date')} and {fx.get('last_date')} the subject received funds from {fx.get('senders')} distinct senders "
                        f"totalling {fx.get('inbound_total')} and forwarded {fx.get('forwarded_total')} ({fx.get('forward_ratio')}) "
                        f"to external accounts shortly after receipt, consistent with money-mule activity."),
        "fan_out": (f"Between {fx.get('first_date')} and {fx.get('last_date')} the subject received {fx.get('preceding_inbound')} and dispersed "
                    f"{fx.get('outbound_total')} to {fx.get('recipients')} recipients within days, consistent with layering through dispersal."),
        "cycle": (f"Between {fx.get('first_date')} and {fx.get('last_date')} funds of {fx.get('start_amount')} moved through a ring of "
                  f"{fx.get('hops')} accounts and returned to the originator as {fx.get('end_amount')}, consistent with round-tripping."),
    }.get(typology, "Activity flagged by network model; typology undetermined.")
    return f"{who} {body} Supporting transaction identifiers are attached. Recommend review for SAR filing."


def _repair(feedback: list[str] | None) -> str:
    """Audit errors from the previous attempt, fed back so a retry is not a repeat of the same greedy draft."""
    if not feedback:
        return ""
    return ("\n\nYour previous draft was rejected by the compliance audit for these reasons:\n"
            + "\n".join(f"- {e}" for e in feedback[:8])
            + "\nRewrite it. State only the listed facts, use dates in YYYY-MM-DD form, and draw no conclusions.")


class HFNarrativeDrafter:
    """Local instruct model drafts the narrative from facts only; the auditor checks every figure."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).eval()
        self.name = f"hf:{model_name}"

    def draft(self, subject: str, kyc: dict, typology: str, facts: list[Fact], feedback: list[str] | None = None) -> str:
        lines = "\n".join(f"- {f.name}: {f.render()}" for f in facts)
        msgs = [{"role": "system", "content": "You write Suspicious Activity Report narratives. Use ONLY the facts given, "
                 "copy every number, date and account id exactly, and do not add any other figures."},
                {"role": "user", "content": f"Subject: {subject}\nSuspected typology: {typology}\nFacts:\n{lines}\n\n"
                 "Write a 3-5 sentence narrative covering who, what, when, how and why it is suspicious."
                 + _repair(feedback)}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self.torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=220, do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class ClaudeNarrativeDrafter:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def draft(self, subject: str, kyc: dict, typology: str, facts: list[Fact], feedback: list[str] | None = None) -> str:
        lines = "\n".join(f"- {f.name}: {f.render()}" for f in facts)
        resp = self.client.messages.create(
            model=self.model, max_tokens=2000, output_config={"effort": "low"},
            system="You write Suspicious Activity Report narratives. Use ONLY the given facts; copy figures exactly; add no other numbers.",
            messages=[{"role": "user", "content": f"Subject: {subject}\nTypology: {typology}\nFacts:\n{lines}\n\nWrite a 3-5 sentence narrative."
                       + _repair(feedback)}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined")
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def facts_for_hit(hit, ledger: pd.DataFrame, kyc: dict) -> list[Fact]:
    rows = ledger[ledger.txn_id.isin(hit.txn_ids)]
    ids = rows.txn_id.tolist()
    facts = [Fact("first_date", fmt_date(int(rows.ts.min())), "date", ids, "min_ts"),
             Fact("last_date", fmt_date(int(rows.ts.max())), "date", ids, "max_ts"),
             Fact("expected_monthly", round(float(kyc.get("expected_monthly", 0)), 2), "amount")]
    acct = hit.account
    if hit.typology == "structuring":
        dep = rows[rows.channel == "cash_deposit"]
        facts += [Fact("deposits", len(dep), "count", dep.txn_id.tolist(), "count"),
                  Fact("total", round(float(dep.amount.sum()), 2), "amount", dep.txn_id.tolist(), "sum"),
                  Fact("max_single", round(float(dep.amount.max()), 2), "amount"),
                  Fact("ctr_threshold", 10_000.0, "amount")]   # regulatory constant, not a ledger figure
        out = ledger[(ledger.src == acct) & ledger.cross_border & (ledger.ts >= rows.ts.min()) & (ledger.ts <= rows.ts.max() + 3 * DAY)]
        if len(out):
            facts.append(Fact("outbound_total", round(float(out.amount.sum()), 2), "amount", out.txn_id.tolist(), "sum"))
    elif hit.typology == "fan_in_mule":
        inb, outb = rows[rows.dst == acct], rows[rows.src == acct]
        facts += [Fact("senders", int(inb.src.nunique()), "count", inb.txn_id.tolist(), "nunique_src"),
                  Fact("inbound_total", round(float(inb.amount.sum()), 2), "amount", inb.txn_id.tolist(), "sum"),
                  Fact("forwarded_total", round(float(outb.amount.sum()), 2), "amount", outb.txn_id.tolist(), "sum"),
                  Fact("forward_ratio", round(float(outb.amount.sum() / max(1, inb.amount.sum())), 3), "ratio")]
    elif hit.typology == "fan_out":
        inb, outb = rows[rows.dst == acct], rows[rows.src == acct]
        facts += [Fact("recipients", int(outb.dst.nunique()), "count", outb.txn_id.tolist(), "nunique_dst"),
                  Fact("outbound_total", round(float(outb.amount.sum()), 2), "amount", outb.txn_id.tolist(), "sum"),
                  Fact("preceding_inbound", round(float(inb.amount.sum()), 2), "amount", inb.txn_id.tolist(), "sum")]
    elif hit.typology == "cycle":
        r = rows.sort_values("ts")
        facts += [Fact("hops", len(r), "count", r.txn_id.tolist(), "count"),
                  Fact("start_amount", round(float(r.amount.iloc[0]), 2), "amount"),
                  Fact("end_amount", round(float(r.amount.iloc[-1]), 2), "amount")]
    return facts
