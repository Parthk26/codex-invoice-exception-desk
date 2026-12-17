"""Writes to the mock ERP (mock_system/ at the repo root). Called only once a decision is final/approved."""
from __future__ import annotations

import json

from . import config, tracing

STATUS = {"pay": "approved_for_payment", "hold": "on_hold", "escalate": "escalated"}


def write_erp(result: dict, approved_by: str) -> dict:
    rec = {"invoice_id": result["invoice_id"], "status": STATUS[result["decision"]],
           "decision": result["decision"], "reason": result["reason_code"],
           "other_reasons": result.get("other_reasons", []), "amount": result["amount"],
           "time": tracing.now_iso(), "approved_by": approved_by, "case_id": result["case_id"],
           "trace_id": result["trace_id"]}
    path = config.mock_system_dir() / "erp_payment_status.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tracing.log("write", target=str(path), record=rec)
    return {"erp": str(path)}


def write_outbox(invoice_id: str, letter: dict) -> str:
    path = config.mock_system_dir() / "outbox" / f"{invoice_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"**Subject:** {letter['subject']}\n\n{letter['body'].strip()}\n", encoding="utf-8")
    tracing.log("write", target=str(path), letter_source=letter.get("source"))
    return str(path)


def commit(result: dict, letter: dict | None, approved_by: str) -> dict:
    written = write_erp(result, approved_by)
    if result["decision"] == "hold" and letter:
        written["outbox"] = write_outbox(result["invoice_id"], letter)
    return written
