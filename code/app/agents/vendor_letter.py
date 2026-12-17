"""Vendor Letter agent: writes the hold email to the vendor (AP-POL §9.1). Runs only for holds.

It gets the held lines with exact figures from the tools and must mention every affected line.
If the model fails or misses a line, a deterministic template letter is used instead.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import llm, tracing

ASK = {"QTY_SHORT": "a credit note for the quantity not received, or proof of delivery for it",
       "PRICE_VARIANCE": "a credit note for the price difference, or a corrected invoice at the agreed price",
       "GST_MISMATCH": "a corrected invoice with the correct GST rate",
       "MISSING_GRN": "proof of delivery (delivery challan signed by our stores) so the goods receipt can be posted"}


def inr(x: float) -> str:
    """Indian digit grouping: 1351706.41 -> ₹13,51,706.41."""
    whole, frac = f"{abs(x):.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ("-" if x < 0 else "") + "₹" + ",".join(groups + [tail]) + "." + frac


class Letter(BaseModel):
    subject: str = Field(min_length=5)
    body: str = Field(min_length=40)


def issues(invoice: dict, reasons: list[str], lines: list[dict]) -> list[dict]:
    """Facts the letter must contain: per affected line, what we expected vs what was invoiced."""
    out = []
    for l in lines:
        q, p, g = l.get("qty") or {}, l.get("price") or {}, l.get("gst") or {}
        if "QTY_SHORT" in reasons and q and not q.get("ok", True):
            out.append({"line_id": l["line_id"], "item": l["item_code"], "problem": "quantity",
                        "expected": f"{q['qty_received']} units received", "invoiced": f"{q['qty_invoiced']} units"})
        if "PRICE_VARIANCE" in reasons and p and not p.get("ok", True):
            out.append({"line_id": l["line_id"], "item": l["item_code"], "problem": "unit price",
                        "expected": f"{inr(p['reference_unit_price'])} ({p['reference_source']})",
                        "invoiced": inr(p["invoiced_unit_price"])})
        if "GST_MISMATCH" in reasons and g and not g.get("ok", True):
            out.append({"line_id": l["line_id"], "item": l["item_code"], "problem": "GST rate",
                        "expected": f"{g['master_gst_rate']}%", "invoiced": f"{g['invoiced_gst_rate']}%"})
    if "MISSING_GRN" in reasons:
        out.append({"line_id": "all lines", "item": "-", "problem": "no goods receipt",
                    "expected": f"a goods receipt against {invoice['po_id']}", "invoiced": "goods not yet receipted"})
    return out


def template(invoice: dict, vendor_name: str, reasons: list[str], facts: list[dict]) -> dict:
    rows = "\n".join(f"| {f['line_id']} | {f['item']} | {f['problem']} | {f['expected']} | {f['invoiced']} |"
                     for f in facts)
    asks = "\n".join(f"- {ASK[r]}" for r in reasons if r in ASK)
    body = f"""Dear {vendor_name},

Your invoice {invoice['vendor_invoice_no']} (our reference {invoice['invoice_id']}) dated {invoice['invoice_date']} \
against {invoice['po_id']}, for {inr(invoice['total'])}, is on hold because it does not match our records.

| Line | Item | Issue | What we expected | What was invoiced |
| --- | --- | --- | --- | --- |
{rows}

To release the invoice, please send:
{asks}

Regards,
Accounts Payable, Kestrel Auto Components Pvt Ltd"""
    return {"subject": f"Invoice {invoice['vendor_invoice_no']} ({invoice['invoice_id']}) on hold", "body": body}


class VendorLetterAgent:
    name = "vendor_letter"

    def run(self, invoice: dict, vendor_name: str, reasons: list[str], lines: list[dict]) -> dict:
        facts = issues(invoice, reasons, lines)
        fallback = template(invoice, vendor_name, reasons, facts)
        if not llm.llm_enabled():
            return {**fallback, "source": "template"}
        prompt = f"""Write a short, polite email from Kestrel Auto Components accounts payable to the vendor
{vendor_name}, telling them invoice {invoice['vendor_invoice_no']} (our ref {invoice['invoice_id']}, dated
{invoice['invoice_date']}, PO {invoice['po_id']}, total {inr(invoice['total'])}) is on hold.
For EVERY affected line below, state the line ID, what we expected and what they invoiced, using these exact figures:
{facts}
Ask them to send: {[ASK[r] for r in reasons if r in ASK]}.
Do not mention internal checks, fraud, other vendors, or anything not listed here. Do not promise payment dates.
Reply with JSON: {{"subject": "...", "body": "<markdown email body>"}}"""
        try:
            msg = llm.chat(agent=self.name, model=llm.model_for("letter"),
                           messages=[{"role": "user", "content": prompt}], json_mode=True, temperature=0.2)
            letter = Letter.model_validate(llm.parse_json(msg.content)).model_dump()
            missing = [f["line_id"] for f in facts if f["line_id"] != "all lines" and f["line_id"] not in letter["body"]]
            if missing:
                tracing.log("validation", agent=self.name, ok=False, problem=f"letter omits lines {missing}",
                            action="template letter used")
                return {**fallback, "source": "template"}
            return {**letter, "source": "llm"}
        except Exception as e:  # noqa: BLE001 - any failure falls back to the template
            tracing.log("validation", agent=self.name, ok=False, problem=f"{type(e).__name__}: {str(e)[:300]}",
                        action="template letter used")
            return {**fallback, "source": "template"}
