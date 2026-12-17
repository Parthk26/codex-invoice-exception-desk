"""Run traces: one JSONL file per run at out/traces/<trace_id>.jsonl.

Every plan, model call (prompt, response, tokens, latency, attempt, error), tool call,
validation and write is one line. The current tracer is held in a context variable so
deep code (llm.py, agents) can log without passing it around.
"""
from __future__ import annotations

import contextvars
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

_current: contextvars.ContextVar["Tracer | None"] = contextvars.ContextVar("tracer", default=None)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"


class Tracer:
    def __init__(self, trace_id: str | None = None, case_id: str | None = None):
        self.trace_id = trace_id or new_id("tr")
        self.case_id = case_id
        self.path: Path = config.out_dir() / "traces" / f"{self.trace_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.stats = {"model_calls": 0, "tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "errors": 0, "started": time.time()}

    def log(self, event: str, **data: Any) -> None:
        rec = {"time": now_iso(), "trace_id": self.trace_id, "case_id": self.case_id, "event": event, **data}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            if event == "model_call":
                self.stats["model_calls"] += 1
                self.stats["prompt_tokens"] += int(data.get("prompt_tokens") or 0)
                self.stats["completion_tokens"] += int(data.get("completion_tokens") or 0)
                if data.get("error"):
                    self.stats["errors"] += 1
            elif event == "tool_call":
                self.stats["tool_calls"] += 1

    def summary(self) -> dict:
        s = dict(self.stats)
        s["seconds"] = round(time.time() - s.pop("started"), 2)
        return s

    def __enter__(self) -> "Tracer":
        self._token = _current.set(self)
        return self

    def __exit__(self, *exc) -> None:
        _current.reset(self._token)


def current() -> Tracer | None:
    return _current.get()


def log(event: str, **data: Any) -> None:
    t = _current.get()
    if t is not None:
        t.log(event, **data)
