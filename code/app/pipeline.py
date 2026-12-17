"""End-to-end run of one case: orchestrate -> specialists (validated) -> decide -> letter -> approve -> write."""
from __future__ import annotations

import contextvars
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, db, decision, llm, rules, tools, tracing, validator, writers
from .agents import SPECIALIST_AGENTS, Orchestrator, VendorLetterAgent
from .agents.orchestrator import guard

STOP_EARLY_CODES = {"DUPLICATE", "VENDOR_BLOCKED"}


def _engine_run(name: str, invoice_id: str) -> dict:
    eng = rules.CHECKS[name](invoice_id)
    return {"finding": {k: v for k, v in eng.items() if k != "data"}, "source": "rules_only", "attempts": 0,
            "problems": [], "engine": eng}


def _plan(invoice_id: str, overview: dict, use_llm: bool) -> tuple[dict, str]:
    if not use_llm:
        plan, _ = guard(None, overview)
        plan["rationale"] = "rules-only mode (USE_LLM=false or no API key)"
        return plan, "rules_only"
    run = Orchestrator().run({"invoice_id": invoice_id})
    model_plan = run.finding
    if run.error:
        tracing.log("validation", agent="orchestrator", ok=False, problems=[run.error])
    if model_plan and "get_invoice_overview" not in [c["name"] for c in run.tool_calls]:
        tracing.log("validation", agent="orchestrator", ok=False, problems=["plan made without the overview tool"])
    plan, corrections = guard(model_plan, overview)
    tracing.log("plan", model_plan=model_plan, final_plan=plan, corrections=corrections)
    return plan, ("agent" if model_plan else "fallback")


def run_specialists(invoice_id: str, overview: dict, plan: dict, use_llm: bool) -> dict[str, dict]:
    inv = db.get_invoice(invoice_id)
    ctx = {"invoice_id": invoice_id, "invoice": inv, "overview": overview}

    def one(name: str) -> dict:
        if not use_llm:
            return _engine_run(name, invoice_id)
        return validator.run_validated(name, SPECIALIST_AGENTS[name], ctx)

    runs: dict[str, dict] = {}
    todo = list(plan["specialists"])
    # Vendor risk first: a duplicate or blocked vendor stops the line checks (configurable).
    if "vendor_risk" in todo:
        todo.remove("vendor_risk")
        runs["vendor_risk"] = one("vendor_risk")
        hit = STOP_EARLY_CODES & set(runs["vendor_risk"]["finding"]["reason_codes"])
        stop = (config.env("STOP_EARLY", "true") or "true").lower() not in ("0", "false", "no")
        if hit and stop and todo:
            for s in todo:
                plan["skipped"][s] = f"stopped early: {sorted(hit)[0]} is escalated whatever the lines say"
            tracing.log("route", action="stop_early", because=sorted(hit), skipped=todo)
            plan["specialists"] = ["vendor_risk"]
            todo = []
    workers = max(1, int(config.env("SPECIALIST_PARALLELISM", "3")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {s: pool.submit(contextvars.copy_context().run, one, s) for s in todo}
        for s in todo:
            runs[s] = futures[s].result()
    return runs


def check_schema(result: dict) -> None:
    """Validate against the pack's schema/result.schema.json (skipped if the pack has no schema folder)."""
    path = config.data_dir() / "schema" / "result.schema.json"
    if not path.is_file():
        return
    import jsonschema

    try:
        jsonschema.validate(result, json.loads(path.read_text(encoding="utf-8")))
        tracing.log("validation", agent="result_schema", ok=True)
    except jsonschema.ValidationError as e:
        tracing.log("validation", agent="result_schema", ok=False, problems=[e.message])
        raise


def _runs_dir() -> Path:
    p = config.out_dir() / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_case(case: dict, auto_approve: bool) -> dict:
    case_id = case["case_id"]
    invoice_id = (case.get("input") or {}).get("invoice_id")
    if not invoice_id:
        raise ValueError("case has no input.invoice_id")
    with tracing.Tracer(case_id=case_id) as tr:
        tr.log("start", case=case, auto_approve=auto_approve, provider=llm.provider(),
               models={r: llm.model_for(r) for r in ("orchestrator", "specialist", "letter")})
        if db.get_invoice(invoice_id) is None:
            tr.log("error", problem=f"invoice {invoice_id} not found")
            raise LookupError(f"invoice {invoice_id} not found in {config.db_path()}")
        use_llm = llm.llm_enabled()
        overview = tools.get_invoice_overview(invoice_id)
        tr.log("tool_call", agent="pipeline", tool="get_invoice_overview", arguments={"invoice_id": invoice_id},
               result=overview)
        plan, plan_source = _plan(invoice_id, overview, use_llm)
        runs = run_specialists(invoice_id, overview, plan, use_llm)
        result = decision.build_result(case_id, invoice_id, overview, plan, runs, tr.trace_id)
        result["plan"]["source"] = plan_source
        result["mode"] = "agents" if use_llm else "rules_only"
        tr.log("decision", decision=result["decision"], reason_code=result["reason_code"],
               other_reasons=result["other_reasons"], needs_human=result["needs_human"])

        letter = None
        if result["decision"] == "hold":
            inv = db.get_invoice(invoice_id)
            vendor = db.get_vendor(inv["vendor_id"]) or {"name": inv["vendor_id"]}
            letter = VendorLetterAgent().run(inv, vendor["name"], [result["reason_code"]] + result["other_reasons"],
                                             result["lines"])
            result["vendor_letter"] = {"subject": letter["subject"], "source": letter["source"]}

        check_schema(result)  # raises before anything is written if the result is malformed
        run_id = tracing.new_id("run")
        result["run_id"] = run_id
        state = {"run_id": run_id, "case": case, "result": result, "letter": letter}
        if result["needs_human"] and not auto_approve:
            result["approval"] = {"status": "pending", "run_id": run_id,
                                  "how": f"python -m app approve {run_id} --action approve|reject|change"}
            tr.log("approval", status="pending", run_id=run_id)
        else:
            by = "auto-approve flag" if result["needs_human"] else "not required (AP-POL-8)"
            result["approval"] = {"status": "approved", "by": by}
            result["written"] = writers.commit(result, letter, by)
            tr.log("approval", status="approved", by=by)
        result["usage"] = tr.summary()
        tr.log("end", usage=result["usage"])
        (_runs_dir() / f"{run_id}.json").write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str),
                                                     encoding="utf-8")
        return result


def approve(run_id: str, action: str, decision_override: str | None = None, reason_override: str | None = None,
            note: str | None = None) -> dict:
    path = _runs_dir() / f"{Path(run_id).name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no paused run {run_id} in {path.parent}")
    state = json.loads(path.read_text(encoding="utf-8"))
    result, letter = state["result"], state.get("letter")
    if result.get("approval", {}).get("status") != "pending":
        raise RuntimeError(f"run {run_id} is not pending (status: {result.get('approval', {}).get('status')})")
    with tracing.Tracer(trace_id=result["trace_id"], case_id=result["case_id"]) as tr:
        if action == "reject":
            result["approval"] = {"status": "rejected", "by": "AP manager", "note": note}
            tr.log("approval", status="rejected", run_id=run_id, note=note)  # nothing is written
        else:
            if action == "change":
                if not reason_override and not decision_override:
                    raise ValueError("--action change needs --reason-code and/or --decision")
                if reason_override:
                    result["reason_code"] = reason_override
                    result["decision"] = decision_override or rules.DECISION_FOR[reason_override]
                else:
                    result["decision"] = decision_override
                if result["decision"] == "hold" and not letter:
                    inv = db.get_invoice(result["invoice_id"])
                    vendor = db.get_vendor(inv["vendor_id"]) or {"name": inv["vendor_id"]}
                    letter = VendorLetterAgent().run(inv, vendor["name"], [result["reason_code"]], result["lines"])
            by = "AP manager" + (" (changed)" if action == "change" else "")
            result["approval"] = {"status": "approved", "by": by, "note": note}
            result["written"] = writers.commit(result, letter, by)
            tr.log("approval", status="approved", action=action, run_id=run_id, decision=result["decision"],
                   reason_code=result["reason_code"], note=note)
    state.update(result=result, letter=letter)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return result
