"""OpenAI provider: defaults, reasoning effort, and dropping parameters a model rejects. No network, no key."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx2 as httpx
import openai

from app import llm


def _bad_request(text: str) -> openai.BadRequestError:
    resp = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid/v1/chat/completions"))
    return openai.BadRequestError(text, response=resp, body={"error": {"message": text}})


def _ok():
    msg = SimpleNamespace(content='{"ok": true}', tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))


class FakeCompletions:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), []

    def create(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self.errors:
            raise self.errors.pop(0)
        return _ok()


class OpenAIProviderTest(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"LLM_PROVIDER": "openai", "LLM_RPM": "0", "OPENAI_API_KEY": "x"})
        self.env.start()
        for v in ("ORCHESTRATOR_MODEL", "SPECIALIST_MODEL", "LETTER_MODEL", "OPENAI_REASONING_EFFORT"):
            os.environ.pop(v, None)
        llm._unsupported.clear()
        self.events = []
        self.log = mock.patch.object(llm.tracing, "log", lambda kind, **kw: self.events.append((kind, kw)))
        self.log.start()

    def tearDown(self):
        self.log.stop()
        self.env.stop()
        llm._unsupported.clear()

    def _run(self, errors, **kw):
        comp = FakeCompletions(errors)
        fake = SimpleNamespace(chat=SimpleNamespace(completions=comp))
        with mock.patch.object(llm, "client", lambda: fake):
            msg = llm.chat(agent="t", model=kw.pop("model", "gpt-6.2-sol"),
                           messages=[{"role": "user", "content": "hi"}], **kw)
        return msg, comp.calls

    def test_defaults(self):
        self.assertEqual(llm.provider(), "openai")
        self.assertEqual(llm.model_for("orchestrator"), "gpt-6.2-sol")
        self.assertEqual(llm.model_for("specialist"), "gpt-6-luna")
        self.assertTrue(llm.llm_enabled())

    def test_luna_tools_use_effort_none(self):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        _, calls = self._run([], model="gpt-6-luna", tools=tools)
        self.assertEqual(calls[0]["reasoning_effort"], "none")
        _, calls = self._run([], model="gpt-6.2-sol", tools=tools)
        self.assertNotIn("reasoning_effort", calls[0])

    def test_rejected_temperature_is_dropped_and_remembered(self):
        msg, calls = self._run([_bad_request("Unsupported parameter: 'temperature' is not supported with this model.")])
        self.assertEqual(msg.content, '{"ok": true}')
        self.assertIn("temperature", calls[0])
        self.assertNotIn("temperature", calls[1])
        self.assertIn("model_param_dropped", [k for k, _ in self.events])
        _, calls = self._run([])  # next call to the same model skips it from the start
        self.assertNotIn("temperature", calls[0])

    def test_other_bad_request_is_fatal(self):
        with self.assertRaises(llm.LLMError):
            self._run([_bad_request("messages: invalid role")])


if __name__ == "__main__":
    unittest.main()
