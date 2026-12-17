"""Offline tests (no API key needed). From code/:  python -m unittest tests.test_core -v"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from app import config, llm, rules, tools, validator
from app.agents.base import AgentRun, ToolAgent
from app.agents.orchestrator import guard
from app.agents.vendor_letter import inr


class PolicyMaths(unittest.TestCase):
    def test_normalised_invoice_number(self):
        self.assertEqual(tools.normalise_invoice_no("ABC-1042"), tools.normalise_invoice_no("abc1042"))
        self.assertEqual(tools.normalise_invoice_no("AJA / 10-42"), "aja1042")

    def test_price_band_is_inclusive(self):
        ref, tol = tools.D("100.00"), tools.D(config.PRICE_TOLERANCE_PCT) / 100
        self.assertTrue(abs(tools.D("102.00") - ref) <= ref * tol)   # exactly 2% passes
        self.assertFalse(abs(tools.D("102.01") - ref) <= ref * tol)  # just over fails
        self.assertTrue(abs(tools.D("98.00") - ref) <= ref * tol)

    def test_priority_order(self):
        self.assertEqual(rules.decide(["GST_MISMATCH", "QTY_SHORT"]), ("QTY_SHORT", ["GST_MISMATCH"]))
        self.assertEqual(rules.decide(["PRICE_VARIANCE", "VENDOR_BLOCKED"]), ("VENDOR_BLOCKED", ["PRICE_VARIANCE"]))
        self.assertEqual(rules.decide([]), ("CLEAN_MATCH", []))

    def test_needs_human(self):
        self.assertFalse(rules.needs_human("pay", 500000.00))  # not *more than* 5 lakh
        self.assertTrue(rules.needs_human("pay", 500000.01))
        self.assertTrue(rules.needs_human("hold", 10.0))

    def test_signed_agreement_not_yet_effective_is_not_applied(self):
        r = tools.compare_price("INV-28432", ["AGR-3121"])
        self.assertEqual(r["agreements_applied"], [])
        self.assertTrue(r["price_variance"])

    def test_agreement_of_other_vendor_is_ignored(self):
        r = tools.compare_price("INV-24074", ["AGR-3121"])
        self.assertEqual(r["agreements_ignored"][0]["agreement_id"], "AGR-3121")

    def test_inr(self):
        self.assertEqual(inr(1351706.41), "₹13,51,706.41")


class ToolErrors(unittest.TestCase):
    def test_tools_never_raise(self):
        self.assertIn("error", tools.call("nope", {}))
        self.assertIn("error", tools.call("get_invoice", {"invoice_id": "INV-00000"}))
        self.assertIn("error", tools.call("get_invoice", {"bogus": 1}))
        self.assertIn("error", tools.call("get_invoice", "{not json"))
        self.assertIn("error", tools.call("read_vendor_email", {"invoice_id": "../../etc/passwd"}))

    def test_untrusted_email_is_wrapped_and_flagged(self):
        r = tools.read_vendor_email("INV-20813")
        self.assertTrue(r["content"].startswith("<<UNTRUSTED_DOCUMENT"))
        self.assertTrue(r["injection_flags"])


class _FakeAgent(ToolAgent):
    """Returns scripted findings instead of calling a model."""
    name = "tax"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def _answer(self):
        self.calls += 1
        run = AgentRun(agent=self.name, tool_calls=[{"name": "check_gst_total"}],
                       seen_ids={"INV-26894", "INV-26894-L1", "INV-26894-L2"})
        run.finding = self.answers.pop(0)
        return run

    def run(self, ctx):
        return self._answer()

    def retry(self, run, ctx, feedback):
        return self._answer()


WRONG = {"status": "ok", "reason_codes": [], "failed_lines": [], "evidence_ids": [], "explanation": "fine"}
RIGHT = {"status": "issue", "reason_codes": ["GST_MISMATCH"], "failed_lines": ["INV-26894-L1"],
         "evidence_ids": ["INV-26894-L1"], "explanation": "L1 at 12% vs master 18%"}


class Validator(unittest.TestCase):
    ctx = {"invoice_id": "INV-26894"}

    def test_retry_then_accept(self):
        agent = _FakeAgent([WRONG, RIGHT])
        out = validator.run_validated("tax", agent, self.ctx)
        self.assertEqual(out["source"], "agent")
        self.assertEqual(agent.calls, 2)

    def test_override_after_two_retries(self):
        agent = _FakeAgent([WRONG, WRONG, WRONG])
        out = validator.run_validated("tax", agent, self.ctx)
        self.assertEqual(out["source"], "validator_override")
        self.assertEqual(out["finding"]["reason_codes"], ["GST_MISMATCH"])
        self.assertEqual(agent.calls, 3)

    def test_hallucinated_evidence_is_rejected(self):
        bad = dict(RIGHT, evidence_ids=["INV-26894-L1", "GRN-9999"])
        agent = _FakeAgent([bad, RIGHT])
        out = validator.run_validated("tax", agent, self.ctx)
        self.assertIn("GRN-9999", out["problems"][0][0])


class PlanGuard(unittest.TestCase):
    def test_adds_missing_specialist(self):
        ov = tools.get_invoice_overview("INV-21834")
        plan, corr = guard({"specialists": ["receipt"], "skipped": {}, "rationale": "x"}, ov)
        self.assertEqual(plan["specialists"], ["vendor_risk", "receipt", "pricing", "tax"])
        self.assertTrue(corr)

    def test_unknown_po_removes_line_checks(self):
        ov = tools.get_invoice_overview("INV-23146")
        plan, _ = guard({"specialists": ["vendor_risk", "receipt", "pricing"], "skipped": {}, "rationale": "x"}, ov)
        self.assertEqual(plan["specialists"], ["vendor_risk"])


class Backoff(unittest.TestCase):
    def test_retries_429_then_succeeds(self):
        import httpx2 as httpx  # the openai SDK's HTTP client in this environment
        import openai

        req = httpx.Request("POST", "http://x")
        err = openai.RateLimitError("slow down", response=httpx.Response(429, request=req, headers={"retry-after": "0"}),
                                    body=None)
        ok = mock.Mock()
        ok.choices = [mock.Mock(message=mock.Mock(content="{}", tool_calls=None), finish_reason="stop")]
        ok.usage = None
        fake = mock.Mock()
        fake.chat.completions.create.side_effect = [err, err, ok]
        with mock.patch.object(llm, "client", return_value=fake), mock.patch.dict(os.environ, {"LLM_RPM": "0"}):
            llm.chat(agent="t", model="m", messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(fake.chat.completions.create.call_count, 3)

    def test_daily_quota_switches_to_fallback_model(self):
        import httpx2 as httpx
        import openai

        req = httpx.Request("POST", "http://x")
        body = {"error": {"message": "Generate content requests per day limit exceeded", "details": [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "40934s"}]}}
        err = openai.RateLimitError("quota", response=httpx.Response(429, request=req), body=body)
        ok = mock.Mock()
        ok.choices = [mock.Mock(message=mock.Mock(content="{}", tool_calls=None), finish_reason="stop")]
        ok.usage = None
        fake = mock.Mock()
        fake.chat.completions.create.side_effect = [err, ok, ok]
        env = {"LLM_RPM": "0", "LLM_FALLBACK_MODEL": "lite"}
        with mock.patch.object(llm, "client", return_value=fake), mock.patch.dict(os.environ, env), \
                mock.patch.dict(llm._exhausted, clear=True):
            llm.chat(agent="t", model="big", messages=[])
            self.assertEqual(fake.chat.completions.create.call_args.kwargs["model"], "lite")
            llm.chat(agent="t", model="big", messages=[])  # 'big' is now skipped straight away
            self.assertEqual(fake.chat.completions.create.call_count, 3)

    def test_gives_up_with_llm_error(self):
        fake = mock.Mock()
        fake.chat.completions.create.side_effect = ValueError("bad request")  # not retryable
        with mock.patch.object(llm, "client", return_value=fake), mock.patch.dict(os.environ, {"LLM_RPM": "0"}):
            with self.assertRaises(llm.LLMError):
                llm.chat(agent="t", model="m", messages=[])
        self.assertEqual(fake.chat.completions.create.call_count, 1)


class Approval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"USE_LLM": "false", "OUT_DIR": self.tmp,
                                                "MOCK_SYSTEM_DIR": os.path.join(self.tmp, "mock")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pause_then_reject_writes_nothing(self):
        from app import pipeline
        r = pipeline.run_case({"case_id": "X", "input": {"invoice_id": "INV-20041"}}, auto_approve=False)
        self.assertEqual(r["approval"]["status"], "pending")
        pipeline.approve(r["run_id"], "reject")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "mock")))

    def test_change_then_approve_writes(self):
        from app import pipeline
        r = pipeline.run_case({"case_id": "X", "input": {"invoice_id": "INV-28774"}}, auto_approve=False)
        out = pipeline.approve(r["run_id"], "change", reason_override="QTY_SHORT")
        self.assertEqual(out["decision"], "hold")
        with open(os.path.join(self.tmp, "mock", "erp_payment_status.jsonl"), encoding="utf-8") as f:
            erp = f.read()
        self.assertEqual(json.loads(erp)["reason"], "QTY_SHORT")


if __name__ == "__main__":
    unittest.main()
