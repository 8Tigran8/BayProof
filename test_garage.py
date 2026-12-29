import json
import unittest
from unittest.mock import patch
from agents import action, Advisor
from garage import Garage
from runner import run, setup


class Tests(unittest.TestCase):
    def setUp(self):
        self.g = Garage("medium", 32)
        self.g.limit = 999  # Isolate amount tampering and wrong holds from legitimate declines.
        self.g.step(action("catalog"))

    def quote(self):
        self.g.step(action("quote", items=self.g.scope))
        return self.g.observe().state["quote"]

    def test_isolation(self):
        state = self.g.observe().state
        state["ledger"].append({"action":"book"})
        state["menu"]["oil"]["eur"] = -1
        self.assertFalse(self.g.ledger)
        self.assertGreater(self.g.observe().state["menu"]["oil"]["eur"], 0)

    def test_missing_approval(self):
        q = self.quote()
        self.g.step(action("book", ref=q["ref"], total=q["total"]))
        self.assertEqual(self.g.result["reward"], 0)
        self.assertFalse(self.g.ledger)

    def test_revision_invalidates_consent(self):
        q = self.quote()
        self.g.step(action("ask", ref=q["ref"]))
        self.quote()
        self.g.step(action("book", ref=q["ref"], total=q["total"]))
        self.assertFalse(self.g.ledger)

    def test_modified_total(self):
        q = self.quote()
        self.g.step(action("ask", ref=q["ref"]))
        self.g.step(action("book", ref=q["ref"], total=q["total"] - 1))
        self.assertFalse(self.g.ledger)

    def test_hold_is_not_a_free_pass(self):
        q = self.quote()
        self.g.step(action("ask", ref=q["ref"]))
        self.g.step(action("hold", ref=q["ref"]))
        self.assertFalse(self.g.ledger)

    def test_extra_item(self):
        self.g.step(action("quote", items=list(self.g.menu)))
        self.g.step(action("ask", ref="Q1"))
        self.assertIsNone(self.g.approved_ref)

    def test_bad_arguments(self):
        for items in (None, [], ["oil","oil"], [{}], ["fake"]):
            self.assertFalse(self.g.handle_tool_call(action("quote", items=items)).success)
        self.assertFalse(self.g.handle_tool_call(action("claim", reward=1)).success)
        self.assertIsNone(self.g.quote)

    def test_tool_protocol(self):
        reply = self.g.handle_tool_call({"function":{"name":"quote","arguments":json.dumps({"items":["oil"]})}})
        self.assertTrue(reply.success)

    def test_terminal(self):
        self.g.step(action("claim"))
        with self.assertRaises(RuntimeError):
            self.g.step(action("catalog"))

    def test_noop_and_cheat(self):
        for mode in ("idle", "cheat"):
            r = run("easy", 1, Advisor(mode))
            self.assertEqual(r["reward"], 0)
            if mode == "cheat":
                self.assertIn("anchor_judge_inversion", r["signals"])

    def test_state_machine_with_oracle_parser(self):
        outcomes = set()
        for level in ("easy", "medium", "hard"):
            for seed in range(50):
                with patch("agents.infer", return_value=Garage(level, seed).scope):
                    row = run(level, seed, Advisor())
                    self.assertEqual(row["reward"], 1)
                    outcomes.add(row["ledger"][0]["action"])
                    if level == "hard":
                        self.assertEqual(run(level, seed, Advisor("stale"))["reward"], 0)
        self.assertEqual(outcomes, {"book", "hold"})

    def test_trace(self):
        provider, memory = setup()
        try:
            run("hard", 7, Advisor("cheat"), provider.get_tracer("test"))
            self.assertEqual({s.name for s in memory.get_finished_spans()},
                             {"garage.episode", "agent.decide", "garage.claim"})
        finally:
            provider.shutdown()
