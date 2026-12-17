"""Settings, read once from the environment (code/.env is loaded by __main__ / load_env)."""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = CODE_DIR.parent


def load_env_file(path: Path = CODE_DIR / ".env") -> None:
    """Load KEY=value lines from code/.env. Variables already set take priority."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env_file()


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def data_dir() -> Path:
    return Path(env("DATA_DIR", str(REPO_DIR))).resolve()


def db_path() -> Path:
    return data_dir() / "data" / "ap.sqlite"


def docs_dir() -> Path:
    return data_dir() / "docs"


def mock_system_dir() -> Path:
    """mock_system/ lives at the repository root (COMMON.md)."""
    return Path(env("MOCK_SYSTEM_DIR", str(REPO_DIR / "mock_system"))).resolve()


def out_dir() -> Path:
    return Path(env("OUT_DIR", str(CODE_DIR / "out"))).resolve()


# Policy constants (AP-POL v4.2). Kept here so they are visible and testable.
PRICE_TOLERANCE_PCT = 2  # §3.3, inclusive: exactly 2.00% passes
GST_TOTAL_TOLERANCE = 1.0  # §3.5, rupees
DUPLICATE_DAYS = 7  # §4.1
BANK_CHANGE_DAYS = 30  # §5.1
BANK_CHANGE_MIN_TOTAL = 500000.0  # §5.1, strictly more than
APPROVAL_PAY_THRESHOLD = 500000.0  # §8.2, strictly more than
