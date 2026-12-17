"""Final decision from accepted specialist findings: AP-POL §7.1 priority, §7 table, §8 approvals."""
from __future__ import annotations

from . import db, rules


def build_result(case_id: str, invoice_id: str, overview: dict, plan: dict, runs: dict[str, dict],
                 trace_id: str) -> dict:
    """runs: specialist -> output of validator.run_validated (or an engine-only equivalent)."""
    inv = db.get_invoice(invoice_id)
    findings = {name: r["finding"] for name, r in runs.items()}
    codes = [c for f in findings.values() for c in f["reason_codes"]]
    if not overview["po_exists"]:
        # Established by the orchestrator's overview tool; receipt/pricing were not run (AP-POL-6.2).
        codes.append("UNKNOWN_PO")
        findings["orchestrator"] = rules.finding(["UNKNOWN_PO"], [], [inv["po_id"], "AP-POL-6.2"],
                                                 f"PO {inv['po_id']} on the invoice does not exist in our records")
    main, others = rules.decide(codes)
    decision = rules.DECISION_FOR[main]
    nh = rules.needs_human(decision, inv["total"])
    # Engine data (exact tool figures) for the specialists that ran feeds the per-line detail.
    line_data = {name: r["engine"] for name, r in runs.items()}
    cites = rules.citations(invoice_id, {**findings, **{f"engine:{k}": v for k, v in line_data.items()}},
                            main, others, nh)
    explanation = " | ".join(f"{name}: {f['explanation']}" for name, f in findings.items())
    return {
        "case_id": case_id,
        "invoice_id": invoice_id,
        "decision": decision,
        "reason_code": main,
        "other_reasons": others,
        "amount": inv["total"],
        "citations": cites,
        "needs_human": nh,
        "trace_id": trace_id,
        "explanation": explanation,
        "failed_lines": sorted({l for f in findings.values() for l in f["failed_lines"]}),
        "lines": rules.line_details(line_data),
        "plan": {"specialists": plan["specialists"], "skipped": plan["skipped"], "rationale": plan["rationale"]},
        "specialists": {name: {"status": r["finding"]["status"], "reason_codes": r["finding"]["reason_codes"],
                               "source": r["source"], "attempts": r["attempts"]} for name, r in runs.items()},
        "validator_override": sorted(n for n, r in runs.items() if r["source"] == "validator_override"),
    }
