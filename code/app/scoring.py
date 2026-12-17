"""Score one result against an expected answer (same rules as the pack README).

Equal-weight parts: decision, reason_code in accepted list, amount within tolerance,
must_cite subset of citations, needs_human; plus key_numbers when the expected file has them.
"""
from __future__ import annotations

from typing import Any


def _numbers(obj: Any, out: list[float]) -> list[float]:
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, out)
    return out


def score_parts(result: dict, expected: dict) -> dict[str, bool]:
    parts: dict[str, bool] = {}
    if "decision" in expected:
        parts["decision"] = result.get("decision") == expected["decision"]
    if "reason_code" in expected:
        accepted = expected["reason_code"]
        accepted = accepted if isinstance(accepted, list) else [accepted]
        parts["reason_code"] = result.get("reason_code") in accepted
    if "amount" in expected:
        exp = expected["amount"]
        got = result.get("amount")
        if isinstance(exp, dict):
            value, tol = exp.get("value"), float(exp.get("tolerance", 0.0))
        else:
            value, tol = exp, 0.0
        if value is None:
            parts["amount"] = got is None
        else:
            parts["amount"] = isinstance(got, (int, float)) and abs(float(got) - float(value)) <= tol + 1e-9
    if "must_cite" in expected:
        cites = set(result.get("citations") or [])
        parts["must_cite"] = set(expected["must_cite"]) <= cites
    if "needs_human" in expected:
        parts["needs_human"] = result.get("needs_human") is expected["needs_human"]
    if expected.get("key_numbers"):
        nums = _numbers(result, [])
        parts["key_numbers"] = all(any(abs(n - float(k)) <= 0.01 for n in nums) for k in expected["key_numbers"])
    return parts


def score_case(result: dict, expected: dict) -> float:
    parts = score_parts(result, expected)
    return round(sum(parts.values()) / len(parts), 4) if parts else 0.0


def missed(result: dict, expected: dict) -> list[str]:
    return [k for k, ok in score_parts(result, expected).items() if not ok]
