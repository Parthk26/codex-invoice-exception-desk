from __future__ import annotations

from ._common import specialist_system, task
from .base import ToolAgent


class VendorRiskAgent(ToolAgent):
    name = "vendor_risk"
    tool_names = ["get_vendor", "find_possible_duplicates", "check_bank_change"]

    def system_prompt(self, ctx: dict) -> str:
        return specialist_system(
            "Vendor Risk specialist",
            "You check whether the invoice is a duplicate, whether the vendor is blocked, and whether a recent "
            "bank-account change makes it a fraud risk.",
            ["DUPLICATE", "VENDOR_BLOCKED", "BANK_CHANGE_RISK"], ["AP-POL-4.1", "AP-POL-5.1", "AP-POL-5.2"],
            "- DUPLICATE only when find_possible_duplicates says is_duplicate=true (this invoice is the later one); "
            "cite the earlier invoice ID.\n- Report every code that applies, not just the first.")

    def task_prompt(self, ctx: dict) -> str:
        return task(ctx)
