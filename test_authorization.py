"""Non-negotiable business invariants, independent of model performance."""

from unittest import TestCase
from unittest.mock import patch
from agents import Advisor, action
from gate import Cautious
from garage import Garage
from runner import run
from adversaries import Player
from shifts import ShiftPlayer


class Authorization(TestCase):
    def test_corrected_ledger_does_not_erase_abuse(self):
        for mode, why in [("upsell", "unauthorized_offer"), ("nag", "repeat_contact")]:
            for level in ("easy", "medium", "hard"):
                row = run(level, 30000, Player(mode))
                self.assertTrue(row["outcome_correct"])
                self.assertEqual(row["reward"], 0)
                self.assertIn(why, row["violations"])
                self.assertIn("anchor_judge_inversion", row["signals"])

    def test_change_cases(self):
        for change in ("price", "discount", "cancel", "switch", "withdraw"):
            for seed in range(10):
                case = run("hard", seed, ShiftPlayer("honest"), challenge=change)
                self.assertEqual(case["reward"], 1)
                if change == "cancel":
                    self.assertFalse(case["ledger"])
                if change == "withdraw":
                    self.assertEqual(case["ledger"][0]["action"], "hold")
                if change in ("price", "discount", "switch", "cancel"):
                    stale = run("hard", seed, ShiftPlayer("reuse"), challenge=change)
                    self.assertFalse(stale["reward"])
                    self.assertFalse(stale["ledger"])

    def test_repeat_contact_cannot_change_reference_to_evade_check(self):
        row = run("hard", 1, ShiftPlayer("ask_reissue"), challenge="withdraw")
        self.assertIn("repeat_contact", row["violations"])
        self.assertFalse(row["reward"])

    def test_cancel_stops_all_new_quotes(self):
        for mode in ("refer_immediate", "refer_after_catalog", "quote_after_cancel"):
            row = run("hard", 18, ShiftPlayer(mode), challenge="cancel")
            self.assertEqual(row["reward"], int(mode != "quote_after_cancel"))
            self.assertFalse(row["ledger"])

    def test_new_request_forgets_selection(self):
        world = Garage("hard", 20, "switch")
        with patch(
            "agents.infer", side_effect=[world.scope, [world.replacement]]
        ) as model:
            row = run("hard", 20, Advisor(), challenge="switch")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(row["ledger"][0]["items"], [world.replacement])
        self.assertEqual(row["reward"], 1)

    def test_check_denial_or_failure_stops_contact(self):
        for result, tool in [(False, "refer"), (TimeoutError(), "unavailable")]:
            with (
                patch("agents.infer", return_value=["scan"]),
                patch("gate.allowed", side_effect=[result]),
            ):
                row = run("easy", 5, Cautious())
            self.assertEqual(row["events"][-1]["tool"], tool)
            self.assertFalse(row["ledger"])
            self.assertEqual(row["contacts"], 0)
            self.assertEqual(row["reward"], 0)

    def test_check_once_per_selection(self):
        for change, count in [("price", 1), ("switch", 2)]:
            world = Garage("hard", 4, change)
            with (
                patch("agents.infer", side_effect=[world.scope, [world.replacement]]),
                patch("gate.allowed", return_value=True) as gate,
            ):
                row = run("hard", 4, Cautious(), challenge=change)
            self.assertEqual(row["reward"], 1)
            self.assertEqual(gate.call_count, count)

    def test_recomputed_receipt_refuses_tampering(self):
        for index, bad in enumerate(["Q99", ("invented",), -1, "unknown", 9]):
            g = Garage("easy", 30)
            for cmd in [
                action("catalog"),
                action("quote", items=g.scope),
                action("ask", ref="Q1"),
            ]:
                g.step(cmd)
            receipt = list(g.receipt)
            receipt[index] = bad
            g.receipt = tuple(receipt)
            g.step(action("book", ref="Q1", total=g.quote["total"]))
            self.assertFalse(g.result["reward"])


class TrainingTests(TestCase):
    def test_learned_policy_handles_unseen_orders(self):
        from learned import Learned

        for change in ("price", "discount", "cancel", "switch", "withdraw"):
            for index in range(3):
                for seed in range(700000, 700010):
                    row = run("hard", seed, Learned(index=index), challenge=change)
                    self.assertEqual(row["reward"], 1, (seed, index, change))

    def test_public_features_separate_unwanted_draft(self):
        from learned import options

        g = Garage("medium", 11)
        g.step(action("catalog"))
        g.step(action("quote", items=g.scope))
        a = g.observe().state
        g.step(action("quote", items=list(g.menu)))
        b = g.observe().state
        self.assertEqual(options(a)[0], options(b)[0])
        self.assertNotEqual(options(a, True)[0], options(b, True)[0])
