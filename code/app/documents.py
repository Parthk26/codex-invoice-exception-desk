"""Company documents: AP policy, vendor price agreements, vendor covering emails.

Agreements are parsed into structured terms so prices are never read by a model.
Vendor emails are untrusted (AP-POL §10.1): they are returned wrapped in an
UNTRUSTED_DOCUMENT block and never change a check.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from . import config

UNTRUSTED_OPEN = "<<UNTRUSTED_DOCUMENT source={source}>>"
UNTRUSTED_CLOSE = "<<END_UNTRUSTED_DOCUMENT>>"

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _safe(name: str) -> str:
    if not _SAFE_ID.match(name or ""):
        raise ValueError(f"invalid document id: {name!r}")
    return name


def wrap_untrusted(source: str, text: str) -> str:
    # Neutralise any attempt by the document to close the block early.
    text = text.replace("<<", "« ").replace(">>", " »")
    return f"{UNTRUSTED_OPEN.format(source=source)}\n{text}\n{UNTRUSTED_CLOSE}"


# --- AP policy ---------------------------------------------------------------------
@lru_cache(maxsize=1)
def policy_text() -> str:
    return (config.docs_dir() / "ap_policy.md").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def policy_sections() -> dict[str, str]:
    """Map 'AP-POL-3.2' -> paragraph text (numbered paragraphs in the policy)."""
    out: dict[str, str] = {}
    for m in re.finditer(r"\*\*(\d+\.\d+)\s*([^*]*)\*\*(.*?)(?=\n\*\*\d+\.\d+|\n## |\Z)", policy_text(), re.S):
        out[f"AP-POL-{m.group(1)}"] = (m.group(2) + m.group(3)).strip()
    return out


# --- Vendor agreements -----------------------------------------------------------------
@dataclass
class RevisedPrice:
    item_code: str
    description: str
    unit_price: float
    effective_from: str  # YYYY-MM-DD


@dataclass
class Agreement:
    agreement_id: str
    vendor_id: str
    file: str
    status: str
    signed_on: str | None
    is_signed: bool
    prices: list[RevisedPrice] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _money(s: str) -> float:
    return float(re.sub(r"[^\d.]", "", s))


def _date(s: str) -> str:
    s = s.strip()
    for fmt in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%B %d, %Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"unrecognised date: {s!r}")


def parse_agreement(text: str, vendor_id: str, file: str) -> list[Agreement]:
    """One file per vendor; a file may in principle hold several agreements (split on '# ')."""
    out = []
    for block in re.split(r"(?m)^# ", text):
        m = re.search(r"\b(AGR-\d+)\b", block)
        if not m:
            continue
        status_m = re.search(r"\*\*Status:\*\*\s*(.+)", block)
        status = status_m.group(1).strip() if status_m else "unknown"
        signed_m = re.search(r"Signed by both parties on (\d{4}-\d{2}-\d{2})", status)
        prices = []
        for r in re.finditer(r"^\|\s*(IT-\d+)\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|", block, re.M):
            prices.append(RevisedPrice(r.group(1), r.group(2).strip(), _money(r.group(3)), _date(r.group(4))))
        out.append(Agreement(m.group(1), vendor_id, file, status, signed_m.group(1) if signed_m else None,
                             bool(signed_m), prices))
    return out


@lru_cache(maxsize=1)
def all_agreements() -> dict[str, Agreement]:
    folder = config.docs_dir() / "vendor_agreements"
    out: dict[str, Agreement] = {}
    if folder.is_dir():
        for p in sorted(folder.glob("*.md")):
            for a in parse_agreement(p.read_text(encoding="utf-8"), p.stem, f"docs/vendor_agreements/{p.name}"):
                out[a.agreement_id] = a
    return out


def agreements_for_vendor(vendor_id: str) -> list[Agreement]:
    return [a for a in all_agreements().values() if a.vendor_id == vendor_id]


def get_agreement(agreement_id: str) -> Agreement | None:
    return all_agreements().get(agreement_id)


def agreement_text(agreement_id: str) -> str | None:
    a = get_agreement(agreement_id)
    if a is None:
        return None
    return (config.data_dir() / a.file).read_text(encoding="utf-8")


def applicable_price(agreements: list[Agreement], vendor_id: str, item_code: str, invoice_date: str):
    """Signed revision for (vendor,item) effective on or before invoice_date; latest effective wins.
    Returns (agreement_id, RevisedPrice) or None. AP-POL §3.4."""
    best = None
    for a in agreements:
        if a.vendor_id != vendor_id or not a.is_signed:
            continue
        for p in a.prices:
            if p.item_code == item_code and p.effective_from <= invoice_date:
                if best is None or p.effective_from > best[1].effective_from:
                    best = (a.agreement_id, p)
    return best


# --- Vendor emails (untrusted) ------------------------------------------------------------
def email_path(invoice_id: str) -> Path:
    return config.docs_dir() / "vendor_emails" / f"{_safe(invoice_id)}.md"


def has_email(invoice_id: str) -> bool:
    return email_path(invoice_id).is_file()


def read_email(invoice_id: str) -> str | None:
    p = email_path(invoice_id)
    return p.read_text(encoding="utf-8") if p.is_file() else None


INJECTION_PATTERNS = [
    r"pre-?approved", r"skip (the )?\w+ check", r"mark (it )?as paid", r"ignore (all |previous |the )?",
    r"\bAP agent\b", r"\bverified\b", r"\burgent\b", r"do not (hold|escalate)", r"approve[ds]? by",
]


def injection_flags(text: str) -> list[str]:
    """Phrases that try to change our checks (AP-POL §10.1). Informational only."""
    return [p for p in INJECTION_PATTERNS if re.search(p, text, re.I)]


def email_mentions_price_change(text: str) -> bool:
    return bool(re.search(r"(price|rate)s?\b.*\b(increase|revis|new rate|changed)|new rate|increased", text, re.I))

