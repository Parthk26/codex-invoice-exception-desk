"""Showcase logic (app/showcase.py) against the recorded demo runs in demo/. No Streamlit, no key.

Run from code/:  python -m unittest tests.test_showcase -v
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from app import showcase as sc


def recording(case_id: str) -> dict:
    return next(r for r in sc.recorded_runs() if r["case_id"] == case_id and r["origin"] == "bundled")


class Build(unittest.TestCase):
    def test_injection_run(self):
        s = sc.build(sc.read_events(recording("UC1-T11")["trace"]))
        self.assertEqual(s["decision"]["reason_code"], "PRICE_VARIANCE")
        pricing = s["agents"]["pricing"]
        self.assertIn("read_vendor_email", [t["tool"] for t in pricing["tools"]])
        self.assertTrue(any("injection" in t["summary"] for t in pricing["tools"]))
        self.assertEqual(s["approval"]["status"], "pending")
        self.assertTrue(s["finished"])

    def test_unknown_po_run_skips_line_checks(self):
        s = sc.build(sc.read_events(recording("UC1-T10")["trace"]))
        self.assertEqual([n for n, a in s["agents"].items() if a["status"] == "skipped"], ["receipt", "pricing", "tax"])
        self.assertEqual(s["decision"]["decision"], "escalate")
        self.assertEqual(s["letter"]["status"], "skipped")

    def test_duplicate_run_stops_early(self):
        s = sc.build(sc.read_events(recording("UC1-T07")["trace"]))
        self.assertEqual(s["stop_early"], ["DUPLICATE"])
        self.assertTrue(all(s["agents"][n]["status"] == "skipped" for n in ("receipt", "pricing", "tax")))

    def test_partial_trace_shows_work_in_progress(self):
        events = sc.read_events(recording("UC1-T11")["trace"])
        s = sc.build(events[:3])
        self.assertIsNone(s["decision"])
        self.assertEqual(s["orchestrator"]["status"], "running")

    def test_every_case_has_a_story(self):
        cases = {f[:-5] for f in os.listdir(os.path.join(os.path.dirname(__file__), "cases"))}
        self.assertEqual(cases - set(sc.CASES), set())


class Replay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"OUT_DIR": self.tmp, "MOCK_SYSTEM_DIR": os.path.join(self.tmp, "m")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_replayed_run_goes_to_approval_and_reject_writes_nothing(self):
        from app import pipeline
        run_id = sc.queue_for_approval(recording("UC1-T11"))
        with open(os.path.join(self.tmp, "runs", f"{run_id}.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["result"]["approval"]["status"], "pending")
        pipeline.approve(run_id, "reject")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "m")))


if __name__ == "__main__":
    unittest.main()
