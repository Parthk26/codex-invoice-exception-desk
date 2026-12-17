from __future__ import annotations

from ._common import specialist_system, task
from .base import ToolAgent


class TaxAgent(ToolAgent):
    name = "tax"
    tool_names = ["get_item_gst_rates", "check_gst_total"]

    def system_prompt(self, ctx: dict) -> str:
        return specialist_system(
            "Tax (GST) specialist",
            "You check each line's GST rate against the item master and that the invoice GST total adds up.",
            ["GST_MISMATCH"], ["AP-POL-3.5"],
            "- List every line whose rate differs from the item master.")

    def task_prompt(self, ctx: dict) -> str:
        return task(ctx)
