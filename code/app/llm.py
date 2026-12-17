"""Model client: chat completions against OpenAI (default), or Gemini / Groq through their OpenAI-compatible endpoints.

Keys and addresses come only from OPENAI_API_KEY / OPENAI_BASE_URL, GEMINI_API_KEY / GEMINI_BASE_URL or
GROQ_API_KEY / GROQ_BASE_URL. Parameters a model rejects (temperature, json mode, reasoning effort) are dropped
for that model and the call is retried, logged in the trace.
Reliability: client-side throttle (LLM_RPM), exponential backoff with jitter on 429/5xx/timeouts
(LLM_MAX_TRIES attempts), and every attempt logged to the trace.
"""
from __future__ import annotations

import json
import random
import re
import sys
import threading
import time
from typing import Any

from . import config, tracing


class LLMError(RuntimeError):
    """The model could not be reached after all retries (or is not configured)."""


def provider() -> str:
    return (config.env("LLM_PROVIDER", "openai") or "openai").lower()


def model_for(role: str) -> str:
    """role: orchestrator | specialist | letter."""
    defaults = {"openai": ("gpt-6.2-sol", "gpt-6-luna"),
                "gemini": ("gemini-3.5-flash", "gemini-3.5-flash-lite"),
                "groq": ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")}
    strong, light = defaults.get(provider(), defaults["openai"])
    if role == "orchestrator":
        return config.env("ORCHESTRATOR_MODEL", strong)
    if role == "letter":
        return config.env("LETTER_MODEL", config.env("SPECIALIST_MODEL", light))
    return config.env("SPECIALIST_MODEL", light)


def llm_enabled() -> bool:
    if (config.env("USE_LLM", "true") or "true").lower() in ("0", "false", "no", "off"):
        return False
    key = _KEY_VARS.get(provider(), "OPENAI_API_KEY")
    if config.env(key):
        return True
    global _warned_no_key
    if not _warned_no_key:
        _warned_no_key = True
        print(f"warning: {key} is not set, so running rules-only (no agents). "
              f"Set it in code/.env, or set USE_LLM=false to silence this.", file=sys.stderr)
    return False


_warned_no_key = False
_KEY_VARS = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}


_client = None
_client_lock = threading.Lock()


def client():
    global _client
    with _client_lock:
        if _client is None:
            from openai import OpenAI

            if provider() == "groq":
                key, base = config.env("GROQ_API_KEY"), config.env("GROQ_BASE_URL")
                suffix = "/openai/v1"
            elif provider() == "openai":
                key, base = config.env("OPENAI_API_KEY"), config.env("OPENAI_BASE_URL", "https://api.openai.com/v1")
                suffix = ""
            else:
                key, base = config.env("GEMINI_API_KEY"), config.env("GEMINI_BASE_URL")
                suffix = "/v1beta/openai/"
            if not key or not base:
                raise LLMError(f"{provider()} key or base URL not set (see code/.env.example)")
            _client = OpenAI(api_key=key, base_url=base.rstrip("/") + suffix, max_retries=0,
                             timeout=float(config.env("LLM_TIMEOUT", "120")))
        return _client


# --- throttle -------------------------------------------------------------------------------
class _Throttle:
    """Spaces requests at least 60/rpm seconds apart, process-wide."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> float:
        rpm = float(config.env("LLM_RPM", "10"))
        gap = 60.0 / rpm if rpm > 0 else 0.0
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + gap
        if delay:
            time.sleep(delay)
        return delay

    def push_back(self, seconds: float) -> None:
        with self.lock:
            self.next_at = max(self.next_at, time.monotonic() + seconds)


throttle = _Throttle()


def _retry_delay(e: Exception) -> float | None:
    """Server-suggested wait: Retry-After header, or Gemini's RetryInfo.retryDelay ("40934s") in the body."""
    try:
        return float(e.response.headers.get("retry-after"))
    except (TypeError, ValueError, AttributeError):
        pass
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"](\d+(?:\.\d+)?)s", str(getattr(e, "body", "")) + str(e))
    return float(m.group(1)) if m else None


def _classify(e: Exception) -> tuple[str, float | None]:
    """-> ("retry", delay) | ("exhausted", delay) | ("fatal", None).
    'exhausted' = quota that will not recover within LONG_WAIT (e.g. a per-day free-tier limit)."""
    import openai

    if isinstance(e, (openai.APITimeoutError, openai.APIConnectionError)):
        return "retry", None
    if isinstance(e, openai.APIStatusError) and (e.status_code == 429 or e.status_code >= 500):
        delay = _retry_delay(e)
        per_day = e.status_code == 429 and re.search(r"per ?day|PerDay", str(getattr(e, "body", "")) + str(e))
        if per_day or (delay is not None and delay > LONG_WAIT):
            return "exhausted", delay
        return "retry", delay
    return "fatal", None


LONG_WAIT = 90.0
_OPTIONAL_PARAMS = ("temperature", "response_format", "reasoning_effort")
_unsupported: dict[str, set[str]] = {}  # model -> optional params it rejected, for the rest of this process


def _rejected_param(e: Exception, kwargs: dict) -> str | None:
    """A 400 that names one of our optional parameters -> that parameter (so it can be dropped and retried)."""
    import openai

    if not isinstance(e, openai.BadRequestError):
        return None
    text = (str(getattr(e, "body", "")) + str(e)).lower()
    for p in _OPTIONAL_PARAMS:
        if p in kwargs and p in text:
            return p
    return None


def _reasoning_effort(model: str, has_tools: bool) -> str | None:
    """OpenAI only. OPENAI_REASONING_EFFORT wins; else 'none' for Luna with tools (Chat Completions
    allows function calling on gpt-6-luna only at effort none)."""
    if provider() != "openai":
        return None
    effort = config.env("OPENAI_REASONING_EFFORT")
    if effort:
        return effort
    return "none" if has_tools and "luna" in model else None
_exhausted: dict[str, str] = {}  # model -> reason, for the rest of this process


def fallback_model(model: str) -> str | None:
    fb = config.env("LLM_FALLBACK_MODEL", model_for("specialist"))
    return fb if fb and fb != model and fb not in _exhausted else None


def chat(*, agent: str, model: str, messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, json_mode: bool = False) -> Any:
    """One chat completion with throttle + backoff. Returns the response message object.

    429/5xx/timeouts are retried with exponential backoff (LLM_MAX_TRIES). A quota that will not recover
    soon (per-day limit) marks the model exhausted and switches to LLM_FALLBACK_MODEL, logged in the trace."""
    tries = int(config.env("LLM_MAX_TRIES", "5"))
    if model in _exhausted:
        fb = fallback_model(model)
        if fb is None:
            raise LLMError(f"{agent}: {model} quota exhausted ({_exhausted[model]}) and no fallback model")
        tracing.log("model_fallback", agent=agent, from_model=model, to_model=fb, reason=_exhausted[model])
        model = fb
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if json_mode and not tools:
        kwargs["response_format"] = {"type": "json_object"}
    effort = _reasoning_effort(model, bool(tools))
    if effort:
        kwargs["reasoning_effort"] = effort
    for p in _unsupported.get(model, ()):
        kwargs.pop(p, None)
    last: Exception | None = None
    attempt = 0
    while attempt < tries:
        attempt += 1
        waited = throttle.wait()
        t0 = time.time()
        try:
            resp = client().chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            usage = resp.usage
            tracing.log("model_call", agent=agent, model=model, attempt=attempt, throttle_wait=round(waited, 2),
                        latency_ms=int((time.time() - t0) * 1000), prompt=messages,
                        tools=[t["function"]["name"] for t in tools or []],
                        response={"content": msg.content,
                                  "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments}
                                                 for c in msg.tool_calls or []]},
                        finish_reason=resp.choices[0].finish_reason,
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None), error=None)
            return msg
        except Exception as e:  # noqa: BLE001 - classified below
            last = e
            param = _rejected_param(e, kwargs)
            if param:
                _unsupported.setdefault(model, set()).add(param)
                kwargs.pop(param)
                tracing.log("model_param_dropped", agent=agent, model=model, param=param,
                            error=f"{type(e).__name__}: {str(e)[:300]}")
                attempt -= 1  # a parameter fix is not a failed attempt
                continue
            kind, delay = _classify(e)
            tracing.log("model_call", agent=agent, model=model, attempt=attempt, throttle_wait=round(waited, 2),
                        latency_ms=int((time.time() - t0) * 1000), prompt=messages, response=None,
                        error=f"{type(e).__name__}: {str(e)[:500]}", error_kind=kind,
                        will_retry=kind != "fatal" and attempt < tries)
            if kind == "fatal":
                break
            if kind == "exhausted":
                _exhausted[model] = f"quota exhausted, retry in {delay:.0f}s" if delay else "quota exhausted"
                fb = fallback_model(model)
                if fb is None:
                    break
                tracing.log("model_fallback", agent=agent, from_model=model, to_model=fb, reason=_exhausted[model])
                model = kwargs["model"] = fb
                for p in _unsupported.get(model, ()):
                    kwargs.pop(p, None)
                continue
            if attempt < tries:
                throttle.push_back(min(LONG_WAIT, delay) if delay else
                                   min(60.0, 2.0 * 2 ** (attempt - 1)) + random.uniform(0, 1))
    raise LLMError(f"{agent}: model call failed after retries: {type(last).__name__}: {str(last)[:300]}")


def parse_json(text: str | None) -> dict:
    """Extract the first JSON object from a model reply (tolerates ```json fences and prose)."""
    if not text:
        raise ValueError("empty reply")
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("\n") + 1:] if "\n" in s else s
    start = s.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(s[start:])
    if not isinstance(obj, dict):
        raise ValueError("reply JSON is not an object")
    return obj
