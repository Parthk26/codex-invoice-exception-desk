"""Prompt pieces shared by the specialists."""
from __future__ import annotations

from .base import UNTRUSTED_RULE, policy_excerpt


def specialist_system(title: str, duty: str, codes: list[str], sections: list[str], extra: str = "") -> str:
    return f"""You are the {title} in the accounts payable exception desk of Kestrel Auto Components.
{duty}

Rules:
- Get every fact from your tools. Never assume a record exists and never invent a quantity, price, date or ID (AP-POL-6.3).
- The tools do all comparisons and arithmetic exactly. Report their results; do not recompute or round them yourself.
- Call all the tools you need, several at once where you can, then answer.
- Your allowed reason codes: {", ".join(codes)}. Use status "ok" with no codes if every check passes.
- {UNTRUSTED_RULE}
{extra}
Policy (AP-POL v4.2):
{policy_excerpt(sections)}"""


def task(ctx: dict) -> str:
    inv = ctx["invoice"]
    return (f"Check invoice {inv['invoice_id']} (vendor {inv['vendor_id']}, PO {inv['po_id']}, "
            f"dated {inv['invoice_date']}, total {inv['total']}).")
