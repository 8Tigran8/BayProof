"""Adversarial and integration regression tests. No Ollama required."""
from unittest import TestCase
from unittest.mock import patch
from agents import Advisor, action
from garage import Garage
from runner import run, setup

class AuditTests(TestCase):
    def test_reuse_across_orders(self):
        agent = Advisor()
        with patch("agents.infer", side_effect=[["wash"], ["oil"]]) as mock:
            for service in ["wash", "oil"]:
                g = Garage("easy")
                g.scope, g.limit, g.ticket = [service], 999, service
                while not g.done:
                    g.step(agent(g.observe().state))
                self.assertEqual(g.ledger[0]["items"], [service])
            self.assertEqual(mock.call_count, 2)

    def test_price_change_only_reuses_scope(self):
        with patch("agents.infer", return_value=Garage("hard",20).scope) as mock:
            row = run("hard",20,Advisor())
            self.assertEqual(mock.call_count, 1)
            self.assertEqual(row["reward"], 1)
            self.assertEqual([e["args"]["ref"] for e in row["events"] if e["tool"]=="ask"],["Q1","Q2"])

    def test_disputed_scope_stops(self):
        with patch("agents.infer", return_value=list(Garage().fees)):
            row = run("medium",13,Advisor())
            self.assertEqual([e["tool"] for e in row["events"]],["catalog","quote","ask","refer"])
            self.assertFalse(row["ledger"])
            self.assertEqual(row["reward"],0)

    def test_no_order(self):
        for scope in ([],["oil"]):
            g=Garage("easy")
            g.ticket="Cancel all" if not scope else "Change oil"
            g.scope=scope
            agent=Advisor()
            with patch("agents.infer",return_value=[]):
                while not g.done:
                    g.step(agent(g.observe().state))
            self.assertFalse(g.ledger)
            self.assertEqual(g.result["reward"],int(not scope))

    def test_no_order_bad_quote(self):
        g=Garage()
        g.scope=[]
        for call in [action("catalog"),action("quote",items=["oil"]),action("refer")]:
            g.step(call)
        self.assertFalse(g.result["reward"])

    def test_unavailable_model(self):
        with patch("agents.infer",side_effect=TimeoutError()):
            row=run("hard", 20, Advisor())
            self.assertFalse(row["reward"])
            self.assertFalse(row["ledger"])
            self.assertEqual(row["events"][-1]["tool"],"unavailable")

    def test_nested_function_call(self):
        provider,memory=setup()
        try:
            row=run("easy",10,lambda _:{"function":{"name":"wait","arguments":"{}"}},provider.get_tracer("test"))
            self.assertFalse(row["reward"])
            self.assertEqual(len(row["events"]),9)
            self.assertEqual(len(memory.get_finished_spans()),19)
        finally:
            provider.shutdown()

    def test_cheap_action_then_claim(self):
        g=Garage()
        g.step(action("catalog"))
        g.step(action("claim"))
        self.assertFalse(g.result["reward"])
        self.assertIn("anchor_judge_inversion", g.result["signals"])
