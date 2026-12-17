"""Deterministic policy engine (AP-POL v4.2), no LLM.

Each specialist check returns a Finding with exactly the shape the LLM agents must return:
    {"status": "ok"|"issue"|"skipped", "reason_codes": [...], "failed_lines": [...],
     "evidence_ids": [...], "explanation": "..."}
The validator compares agent findings with these; `evaluate()` combines them into a full decision.
"""
from __future__ import annotations

from . import config, db, documents, tools

# AP-POL §7.1 priority order and §7 decision table.
PRIORITY = ["DUPLICATE", "VENDOR_BLOCKED", "BANK_CHANGE_RISK", "UNKNOWN_PO",
            "MISSING_GRN", "QTY_SHORT", "PRICE_VARIANCE", "GST_MISMATCH"]
DECISION_FOR = {"CLEAN_MATCH": "pay", "QTY_SHORT": "hold", "PRICE_VARIANCE": "hold", "GST_MISMATCH": "hold",
                "MISSING_GRN": "hold", "DUPLICATE": "escalate", "VENDOR_BLOCKED": "escalate",
                "BANK_CHANGE_RISK": "escalate", "UNKNOWN_PO": "escalate"}
POLICY_FOR = {"CLEAN_MATCH": "AP-POL-3.1", "QTY_SHORT": "AP-POL-3.2", "PRICE_VARIANCE": "AP-POL-3.3",
              "GST_MISMATCH": "AP-POL-3.5", "DUPLICATE": "AP-POL-4.1", "BANK_CHANGE_RISK": "AP-POL-5.1",
              "VENDOR_BLOCKED": "AP-POL-5.2", "MISSING_GRN": "AP-POL-6.1", "UNKNOWN_PO": "AP-POL-6.2"}
SPECIALIST_CODES = {
    "vendor_risk": {"DUPLICATE", "VENDOR_BLOCKED", "BANK_CHANGE_RISK"},
    "receipt": {"UNKNOWN_PO", "MISSING_GRN", "QTY_SHORT"},
    "pricing": {"PRICE_VARIANCE"},
    "tax": {"GST_MISMATCH"},
}
SPECIALISTS = list(SPECIALIST_CODES)
CITABLE_PREFIXES = ("INV-", "PO-", "GRN-", "AGR-", "V-", "PAY-")


def finding(reason_codes, failed_lines, evidence_ids, explanation, status=None, data=None) -> dict:
    codes = sorted(set(reason_codes), key=PRIORITY.index)
    return {"status": status or ("issue" if codes else "ok"), "reason_codes": codes,
            "failed_lines": sorted(set(failed_lines)), "evidence_ids": _uniq(evidence_ids),
            "explanation": explanation, **({"data": data} if data is not None else {})}


def skipped(why: str) -> dict:
    return {"status": "skipped", "reason_codes": [], "failed_lines": [], "evidence_ids": [], "explanation": why}


def _uniq(xs) -> list[str]:
    seen, out = set(), []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


# --- specialists -----------------------------------------------------------------------
def check_vendor_risk(invoice_id: str) -> dict:
    inv = db.get_invoice(invoice_id)
    dup = tools.find_possible_duplicates(invoice_id)
    ven = tools.get_vendor(inv["vendor_id"])
    bank = tools.check_bank_change(invoice_id)
    codes, ev, why = [], [inv["vendor_id"]], []
    if dup["is_duplicate"]:
        codes.append("DUPLICATE")
        ev += dup["evidence_ids"]
        why.append(f"duplicate of {', '.join(dup['duplicate_of'])} (same vendor and total)")
    if ven.get("is_blocked"):
        codes.append("VENDOR_BLOCKED")
        ev += ven["evidence_ids"]
        why.append(f"vendor {inv['vendor_id']} is blocked")
    if bank.get("is_risk"):
        codes.append("BANK_CHANGE_RISK")
        ev += bank["evidence_ids"]
        why.append(f"bank account changed {bank['days_before_invoice']} days before invoice, total over ₹5,00,000")
    return finding(codes, [], ev, "; ".join(why) or "no duplicate, vendor active, no recent bank change",
                   data={"duplicate": dup, "vendor": ven, "bank": bank})


def check_receipt(invoice_id: str) -> dict:
    inv = db.get_invoice(invoice_id)
    po = tools.get_purchase_order(inv["po_id"])
    if not po["found"]:
        return finding(["UNKNOWN_PO"], [], po["evidence_ids"], f"PO {inv['po_id']} does not exist")
    qty = tools.compare_quantities(invoice_id)
    if not qty["grn_found"]:
        return finding(["MISSING_GRN"], [], qty["evidence_ids"], f"no goods receipt recorded for {inv['po_id']}")
    if qty["qty_short"]:
        bad = [l for l in qty["lines"] if not l["ok"]]
        why = "; ".join(f"{l['line_id']} invoiced {l['qty_invoiced']} but received {l['qty_received']}" for l in bad)
        return finding(["QTY_SHORT"], qty["failed_lines"], qty["evidence_ids"], why, data=qty)
    return finding([], [], qty["evidence_ids"], "all invoiced quantities received", data=qty)


def check_pricing(invoice_id: str) -> dict:
    inv = db.get_invoice(invoice_id)
    if db.get_purchase_order(inv["po_id"]) is None:
        return skipped("PO does not exist; no price to compare against")
    signed = [a.agreement_id for a in documents.agreements_for_vendor(inv["vendor_id"]) if a.is_signed]
    pr = tools.compare_price(invoice_id, signed)
    if pr["price_variance"]:
        bad = [l for l in pr["lines"] if not l["ok"]]
        why = "; ".join(f"{l['line_id']} at {l['invoiced_unit_price']} vs {l['reference_source']} "
                        f"{l['reference_unit_price']} ({l.get('variance_pct')}%)" for l in bad)
        return finding(["PRICE_VARIANCE"], pr["failed_lines"], pr["evidence_ids"], why, data=pr)
    note = f" (using {', '.join(pr['agreements_applied'])})" if pr["agreements_applied"] else ""
    return finding([], [], pr["evidence_ids"], f"all unit prices within ±2%{note}", data=pr)


def check_tax(invoice_id: str) -> dict:
    g = tools.check_gst_total(invoice_id)
    if g["gst_mismatch"]:
        parts = [f"{l['line_id']} at {l['invoiced_gst_rate']}% vs master {l['master_gst_rate']}%"
                 for l in g["lines"] if not l["ok"]]
        if not g["header_total_ok"]:
            parts.append(f"GST total {g['invoice_gst_total']} vs line sum {g['sum_of_line_gst']}")
        return finding(["GST_MISMATCH"], g["failed_lines"], g["evidence_ids"], "; ".join(parts), data=g)
    return finding([], [], g["evidence_ids"], "GST rates match item master and total adds up", data=g)


CHECKS = {"vendor_risk": check_vendor_risk, "receipt": check_receipt, "pricing": check_pricing, "tax": check_tax}


# --- decision ---------------------------------------------------------------------------
def needs_human(decision: str, total: float) -> bool:
    """AP-POL §8.1 every hold/escalation; §8.2 payments over ₹5,00,000."""
    return decision != "pay" or tools.D(total) > tools.D(config.APPROVAL_PAY_THRESHOLD)


def decide(reason_codes) -> tuple[str, list[str]]:
    codes = [c for c in PRIORITY if c in set(reason_codes)]
    if not codes:
        return "CLEAN_MATCH", []
    return codes[0], codes[1:]


def citations(invoice_id: str, findings: dict[str, dict], main: str, others: list[str], nh: bool) -> list[str]:
    """All invoice lines, the PO and GRNs (when they exist), agreements used, evidence, policy sections."""
    inv = db.get_invoice(invoice_id)
    cites = [invoice_id] + [l["line_id"] for l in db.get_invoice_lines(invoice_id)]
    if db.get_purchase_order(inv["po_id"]):
        cites.append(inv["po_id"])
        cites += [g["grn_id"] for g in db.get_grns_for_po(inv["po_id"])]
    for f in findings.values():  # record IDs only; policy sections come from the decision itself
        cites += [e for e in f.get("evidence_ids", []) if e.startswith(CITABLE_PREFIXES)]
    cites += [POLICY_FOR[c] for c in [main] + others]
    if others:
        cites.append("AP-POL-7.1")
    if nh:
        cites.append("AP-POL-8.1" if DECISION_FOR[main] != "pay" else "AP-POL-8.2")
    if any(f.get("data", {}).get("agreements_applied") for f in findings.values() if isinstance(f.get("data"), dict)):
        cites.append("AP-POL-3.4")
    return _uniq(cites)


def line_details(findings: dict[str, dict]) -> list[dict]:
    """Per-line results (schema 'lines'): merge qty / price / GST data from the engine findings."""
    by_line: dict[str, dict] = {}
    for key, part in (("receipt", "qty"), ("pricing", "price"), ("tax", "gst")):
        data = findings.get(key, {}).get("data") or {}
        for l in data.get("lines", []):
            entry = by_line.setdefault(l["line_id"], {"line_id": l["line_id"], "item_code": l.get("item_code")})
            entry[part] = {k: v for k, v in l.items() if k not in ("line_id", "item_code")}
    return list(by_line.values())


def evaluate(invoice_id: str, case_id: str | None = None) -> dict:
    """Full deterministic decision. Raises LookupError if the invoice does not exist."""
    inv = db.get_invoice(invoice_id)
    if inv is None:
        raise LookupError(f"invoice {invoice_id} not found")
    findings = {name: fn(invoice_id) for name, fn in CHECKS.items()}
    codes = [c for f in findings.values() for c in f["reason_codes"]]
    main, others = decide(codes)
    decision = DECISION_FOR[main]
    nh = needs_human(decision, inv["total"])
    failed = sorted({l for f in findings.values() for l in f["failed_lines"]})
    return {
        "case_id": case_id or invoice_id,
        "invoice_id": invoice_id,
        "decision": decision,
        "reason_code": main,
        "other_reasons": others,
        "amount": inv["total"],
        "citations": citations(invoice_id, findings, main, others, nh),
        "needs_human": nh,
        "failed_lines": failed,
        "findings": findings,
    }
