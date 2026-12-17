from .orchestrator import Orchestrator
from .pricing import PricingAgent
from .receipt import ReceiptAgent
from .tax import TaxAgent
from .vendor_letter import VendorLetterAgent
from .vendor_risk import VendorRiskAgent

SPECIALIST_AGENTS = {"vendor_risk": VendorRiskAgent(), "receipt": ReceiptAgent(),
                     "pricing": PricingAgent(), "tax": TaxAgent()}

__all__ = ["Orchestrator", "VendorLetterAgent", "SPECIALIST_AGENTS"]
