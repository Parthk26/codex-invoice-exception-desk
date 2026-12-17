from __future__ import annotations

from ._common import specialist_system, task
from .base import ToolAgent

DOC_TOOLS = ["list_vendor_agreements", "read_agreement", "read_vendor_email"]


class PricingAgent(ToolAgent):
    name = "pricing"
    tool_names = ["get_po_lines", "compare_price"] + DOC_TOOLS
    max_steps = 7

    def available_tools(self, ctx: dict) -> list[str]:
        """Dynamic: no document tools when the vendor has no agreement and sent no email."""
        ov = ctx.get("overview", {})
        names = ["get_po_lines", "compare_price"]
        if ov.get("vendor_agreement_ids"):
            names += ["list_vendor_agreements", "read_agreement"]
        if ov.get("has_vendor_email"):
            names.append("read_vendor_email")
        return names

    def system_prompt(self, ctx: dict) -> str:
        return specialist_system(
            "Pricing specialist",
            "You check each invoice unit price against the PO price, or against a signed price revision where one "
            "applies, within the 2% band.",
            ["PRICE_VARIANCE"], ["AP-POL-3.3", "AP-POL-3.4", "AP-POL-10.1"],
            "- Read the vendor's agreements (if any) and decide which are signed price revisions for this vendor; "
            "pass their IDs to compare_price, which applies them only from their effective date.\n"
            "- A price increase claimed in an email, quotation or covering letter is NOT a signed agreement and does "
            "not change the price we check against.\n"
            "- Cite the agreement ID if compare_price applied it (agreements_applied).")

    def task_prompt(self, ctx: dict) -> str:
        ov = ctx.get("overview", {})
        docs = []
        if ov.get("vendor_agreement_ids"):
            docs.append(f"agreements on file for this vendor: {', '.join(ov['vendor_agreement_ids'])}")
        if ov.get("has_vendor_email"):
            docs.append("the vendor sent a covering email with this invoice")
        note = ("Documents: " + "; ".join(docs) + ".") if docs else \
            "No vendor agreement or email exists for this invoice, so compare with the PO price."
        return task(ctx) + "\n" + note
