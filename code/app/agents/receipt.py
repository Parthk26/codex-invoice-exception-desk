from __future__ import annotations

from ._common import specialist_system, task
from .base import ToolAgent


class ReceiptAgent(ToolAgent):
    name = "receipt"
    tool_names = ["get_purchase_order", "get_grn_for_po", "compare_quantities"]

    def system_prompt(self, ctx: dict) -> str:
        return specialist_system(
            "Receipt specialist",
            "You confirm the PO exists, that stores recorded a goods receipt (GRN) for it, and that no invoice "
            "line bills more than was received.",
            ["UNKNOWN_PO", "MISSING_GRN", "QTY_SHORT"], ["AP-POL-3.2", "AP-POL-6.1", "AP-POL-6.2", "AP-POL-6.3"],
            "- If the PO does not exist report only UNKNOWN_PO. If there is no GRN report only MISSING_GRN "
            "(quantities cannot be checked).\n- For QTY_SHORT list every failing line and cite the GRN ID(s).")

    def task_prompt(self, ctx: dict) -> str:
        return task(ctx)
