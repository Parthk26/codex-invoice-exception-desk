"""Read-only access to ap.sqlite. The source data is never modified (opened with mode=ro)."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from . import config

_local = threading.local()


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or config.db_path()
    if not path.is_file():
        raise FileNotFoundError(f"ap.sqlite not found at {path} (check DATA_DIR)")
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def _con() -> sqlite3.Connection:
    con = getattr(_local, "con", None)
    if con is None:
        con = _local.con = connect()
    return con


def rows(sql: str, *args) -> list[dict]:
    return [dict(r) for r in _con().execute(sql, args)]


def row(sql: str, *args) -> dict | None:
    r = _con().execute(sql, args).fetchone()
    return dict(r) if r else None


_DROP = ("is_synthetic",)


def _clean(d: dict | None) -> dict | None:
    if d is None:
        return None
    return {k: v for k, v in d.items() if k not in _DROP}


def _clean_all(ds: list[dict]) -> list[dict]:
    return [_clean(d) for d in ds]


# --- invoices -----------------------------------------------------------------
def get_invoice(invoice_id: str) -> dict | None:
    return _clean(row("SELECT * FROM invoices WHERE invoice_id = ?", invoice_id))


def get_invoice_lines(invoice_id: str) -> list[dict]:
    return _clean_all(rows("SELECT * FROM invoice_lines WHERE invoice_id = ? ORDER BY line_no", invoice_id))


def get_vendor_invoices(vendor_id: str) -> list[dict]:
    return _clean_all(rows("SELECT * FROM invoices WHERE vendor_id = ? ORDER BY invoice_date, invoice_id", vendor_id))


def get_payments_for_invoice(invoice_id: str) -> list[dict]:
    return _clean_all(rows("SELECT * FROM payments WHERE invoice_id = ? ORDER BY paid_on", invoice_id))


# --- vendors / items ------------------------------------------------------------
def get_vendor(vendor_id: str) -> dict | None:
    return _clean(row("SELECT * FROM vendors WHERE vendor_id = ?", vendor_id))


def get_items(item_codes: list[str]) -> dict[str, dict]:
    if not item_codes:
        return {}
    marks = ",".join("?" * len(item_codes))
    return {r["item_code"]: _clean(r) for r in rows(f"SELECT * FROM items WHERE item_code IN ({marks})", *item_codes)}


# --- purchase orders / receipts ----------------------------------------------------
def get_purchase_order(po_id: str) -> dict | None:
    return _clean(row("SELECT * FROM purchase_orders WHERE po_id = ?", po_id))


def get_po_lines(po_id: str) -> list[dict]:
    return _clean_all(rows("SELECT * FROM po_lines WHERE po_id = ? ORDER BY line_no", po_id))


def get_grns_for_po(po_id: str) -> list[dict]:
    return _clean_all(rows("SELECT * FROM goods_receipts WHERE po_id = ? ORDER BY received_date, grn_id", po_id))


def get_grn_lines(grn_ids: list[str]) -> list[dict]:
    if not grn_ids:
        return []
    marks = ",".join("?" * len(grn_ids))
    return _clean_all(rows(f"SELECT * FROM grn_lines WHERE grn_id IN ({marks}) ORDER BY grn_id, po_line_no", *grn_ids))
