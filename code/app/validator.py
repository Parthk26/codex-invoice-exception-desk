"""Validator: checks each specialist's finding, retries the agent with feedback, else falls back.

Checks (in order):
  1. the agent produced a schema-valid Finding (Pydantic, in agents/base.py)
  2. it used its tools and only cites IDs that appeared in its own tool results (grounding)
  3. reason codes are within the specialist's remit and status agrees with them
  4. reason codes and failed lines agree with the deterministic policy engine (rules.py)
On failure the agent is asked again in the same conversation (max VALIDATOR_RETRIES, default 2).
If it still disagrees, the engine's finding is used and flagged `validator_override`.
"""
from __future__ import annotations

from . import config, rules, tracing
from .agents.base import AgentRun, ToolAgent

HINT_FIELDS = {
    "vendor_risk": "find_possible_duplicates.is_duplicate, get_vendor.is_blocked, check_bank_change.is_risk",
    "receipt": "get_purchase_order.found, compare_quantities.grn_found, compare_quantities.qty_short / failed_lines",
    "pricing": "compare_price.price_variance / failed_lines (and which signed agreements you passed to it)",
    "tax": "check_gst_total.gst_mismatch / failed_lines",
}


def problems(name: str, run: AgentRun, engine: dict) -> list[str]:
    if run.error:
        return [run.error]
    f = run.finding
    out = []
    if not run.tool_calls:
        out.append("you answered without calling any tool; every fact must come from your tools")
    allowed = rules.SPECIALIST_CODES[name]
    bad = [c for c in f["reason_codes"] if c not in allowed]
    if bad:
        out.append(f"reason codes {bad} are outside your remit; allowed: {sorted(allowed)}")
    if (f["status"] == "issue") != bool(f["reason_codes"]):
        out.append("status must be 'issue' exactly when reason_codes is non-empty")
    ungrounded = [e for e in f["evidence_ids"] if e not in run.seen_ids and not e.startswith("AP-POL-")]
    if ungrounded:
        out.append(f"evidence_ids {ungrounded} did not appear in any of your tool results; cite only real IDs")
    if set(f["reason_codes"]) != set(engine["reason_codes"]):
        out.append(f"your reason_codes {f['reason_codes']} are inconsistent with your tool results; "
                   f"re-read {HINT_FIELDS[name]}")
    elif set(f["failed_lines"]) != set(engine["failed_lines"]):
        out.append("failed_lines must list exactly the invoice lines the comparison tool marked ok=false")
    return out


def run_validated(name: str, agent: ToolAgent, ctx: dict) -> dict:
    """Run one specialist to an accepted finding. Returns {finding, source, attempts, problems, engine}."""
    engine = rules.CHECKS[name](ctx["invoice_id"])
    retries = int(config.env("VALIDATOR_RETRIES", "2"))
    run = agent.run(ctx)
    history = []
    for attempt in range(retries + 1):
        probs = problems(name, run, engine)
        tracing.log("validation", agent=name, attempt=attempt + 1, ok=not probs, problems=probs,
                    finding=run.finding)
        if not probs:
            accepted = dict(run.finding)
            extra = [e for e in engine["evidence_ids"] if e not in accepted["evidence_ids"]]
            if extra:  # keep the agent's answer, but make sure the key IDs are cited
                accepted["evidence_ids"] = accepted["evidence_ids"] + extra
                tracing.log("evidence_completed", agent=name, added=extra)
            return {"finding": accepted, "source": "agent", "attempts": attempt + 1, "problems": history,
                    "engine": engine}
        history.append(probs)
        model_down = run.error and "model call failed" in run.error
        if model_down or attempt == retries:
            break
        run = agent.retry(run, ctx, "\n".join(f"- {p}" for p in probs))
    tracing.log("validator_override", agent=name, problems=history, used=engine["reason_codes"])
    accepted = {k: v for k, v in engine.items() if k != "data"}
    return {"finding": accepted, "source": "validator_override", "attempts": len(history), "problems": history,
            "engine": engine}
