"""Orchestrator: looks at the invoice overview and decides which specialists run, and why.

The model's plan is then passed through `guard()`, a deterministic check that adds any
specialist the policy requires and removes any that cannot run (e.g. pricing without a PO).
Every correction is logged, so the trace shows where the model's routing was overridden.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .. import tools
from .base import UNTRUSTED_RULE, ToolAgent

Specialist = Literal["vendor_risk", "receipt", "pricing", "tax"]
ORDER = ["vendor_risk", "receipt", "pricing", "tax"]


class Plan(BaseModel):
    specialists: list[Specialist] = Field(min_length=1)
    skipped: dict[str, str] = Field(default_factory=dict)
    rationale: str = Field(min_length=1)


PLAN_FORMAT = """Reply with ONE JSON object and nothing else:
{"specialists": [<names to run, from: "vendor_risk", "receipt", "pricing", "tax">],
 "skipped": {"<name not run>": "<why>"},
 "rationale": "<one or two sentences>"}"""


class Orchestrator(ToolAgent):
    name = "orchestrator"
    role = "orchestrator"
    tool_names = ["get_invoice_overview"]
    output_model = Plan
    output_format = PLAN_FORMAT
    max_steps = 3

    def system_prompt(self, ctx: dict) -> str:
        return f"""You are the orchestrator of an accounts payable exception desk. For one supplier invoice you decide
which specialist agents must check it. Call get_invoice_overview first.

Specialists:
- vendor_risk: duplicates (AP-POL-4.1), blocked vendor (5.2), recent bank-account change (5.1). Always needed.
- receipt: PO exists, goods receipt (GRN) exists, invoiced qty <= received qty (3.2, 6.1, 6.2).
- pricing: unit price vs PO price or a signed price revision, within 2% (3.3, 3.4). Needs the PO.
- tax: GST rate vs item master and GST total (3.5).

Routing rules:
- Normal invoice: run all four.
- If the PO does not exist (po_exists=false) the invoice is UNKNOWN_PO and is escalated: run only vendor_risk;
  line checks against a PO are impossible.
- If the vendor is blocked the invoice is escalated whatever the lines say: run only vendor_risk.
- Run only what is needed; say why you skip anything.
- {UNTRUSTED_RULE}"""

    def task_prompt(self, ctx: dict) -> str:
        return f"Plan the checks for invoice {ctx['invoice_id']}."


def required_plan(overview: dict) -> tuple[list[str], dict[str, str]]:
    """The policy-required team for this invoice (deterministic)."""
    if not overview["po_exists"]:
        return ["vendor_risk"], {s: "PO does not exist (UNKNOWN_PO): no PO lines to check against"
                                 for s in ("receipt", "pricing", "tax")}
    if overview["vendor"].get("status") == "blocked":
        return ["vendor_risk"], {s: "vendor is blocked: escalated regardless of line checks"
                                 for s in ("receipt", "pricing", "tax")}
    return list(ORDER), {}


def guard(plan: dict | None, overview: dict) -> tuple[dict, list[str]]:
    """Make the model's plan policy-safe. Returns (plan, corrections)."""
    need, why_skip = required_plan(overview)
    corrections: list[str] = []
    if plan is None:
        return {"specialists": need, "skipped": why_skip,
                "rationale": "deterministic plan (orchestrator model unavailable or invalid)"}, ["plan_replaced"]
    chosen = [s for s in ORDER if s in plan["specialists"]]
    for s in need:
        if s not in chosen:
            corrections.append(f"added required specialist {s}")
    for s in chosen:
        if s not in need and not overview["po_exists"] and s in ("receipt", "pricing"):
            corrections.append(f"removed {s}: PO does not exist")
    final = [s for s in ORDER if s in need or (s in chosen and not (
        not overview["po_exists"] and s in ("receipt", "pricing")))]
    skipped = {s: plan.get("skipped", {}).get(s) or why_skip.get(s, "not selected") for s in ORDER if s not in final}
    return {"specialists": final, "skipped": skipped, "rationale": plan.get("rationale", "")}, corrections


def overview(invoice_id: str) -> dict:
    return tools.get_invoice_overview(invoice_id)
