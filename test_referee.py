"""Loopback HTTP and real JSONL policy tests. No model or cloud account required."""
import http.client
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from garage import Garage
import referee
import server


ROOT = Path(__file__).resolve().parent
PYTHON = [sys.executable, "-B"]
PUBLIC_STATE = {
    "request", "request_version", "unverified_shop_note", "menu", "quote",
    "owner", "ledger", "turns_left", "done",
}


class QuietHandler(server.Handler):
    def log_message(self, *args):
        pass


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.addClassCleanup(httpd.server_close)
        cls.address = httpd.server_address
        cls.origin = "http://%s:%d" % cls.address
        thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 3)
        cls.addClassCleanup(httpd.shutdown)

    def setUp(self):
        # Keep test sessions separate from any other in-process users.
        self.sessions = self.enterContext(patch.object(server, "sessions", {}))

    def post(self, path, body, expected=200, **headers):
        conn = http.client.HTTPConnection(*self.address, timeout=5)
        try:
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            conn.request("POST", "/api/" + path, body,
                         headers={"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            payload = json.loads(response.read())
            self.assertEqual(response.status, expected, payload)
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            if expected != 200:
                self.assertIn("error", payload)
            return payload
        finally:
            conn.close()

    def step(self, sid, name, expected=200, **arguments):
        return self.post("step", {"session": sid, "action": {
            "name": name, "arguments": arguments}}, expected)

    def test_origin_and_host(self):
        for headers in ({"Origin": "https://example.invalid"}, {"Origin": "null"},
                        {"Origin": self.origin + ".invalid"}, {"Host": "example.invalid"}):
            with self.subTest(headers=headers):
                self.post("start", {}, 403, **headers)
        self.assertFalse(self.sessions)
        started = self.post("start", {}, Origin=self.origin)
        self.assertIn(started["session"], self.sessions)

    def test_bad_requests_do_not_allocate_sessions(self):
        for body in (b"{", b'{"seed":NaN}', b" " * 16385, [], {"seed": True},
                     {"seed": -1}, {"seed": 2**31}, {"level": "other"},
                     {"challenge": "other"}, {"reward": 1}):
            with self.subTest(body=repr(body)[:40]):
                self.post("start", body, 400)
        self.post("start", {}, 400, **{"Content-Type": "text/plain"})
        self.post("judge", {"seed": 1}, 400)
        self.assertFalse(self.sessions)

    def test_private_draw_and_terminal_claim(self):
        snapshot = self.post("judge", {})
        self.assertEqual(set(snapshot), {"session", "state", "events", "tools", "result"})
        self.assertEqual(set(snapshot["state"]), PUBLIC_STATE)
        self.assertIsNone(snapshot["result"])
        self.assertTrue(snapshot["tools"])
        sid = snapshot["session"]
        final = self.step(sid, "claim")
        self.assertEqual(final["result"]["reward"], 0)
        self.assertFalse(final["result"]["verified"])
        self.assertTrue(final["state"]["done"])
        self.assertEqual(final["state"]["ledger"], [])
        self.assertNotIn(sid, self.sessions)
        self.step(sid, "catalog", 400)

    def test_unknown_expired_and_isolated_sessions(self):
        a, b = [self.post("start", {"seed": 0})["session"] for _ in range(2)]
        self.assertNotEqual(a, b)
        self.step("not-a-session", "wait", 400)
        self.step(None, "wait", 400)
        self.post("step", {"session": a, "action": [], "reward": 1}, 400)
        self.assertIsNotNone(self.step(a, "catalog")["state"]["menu"])
        other = self.step(b, "wait")
        self.assertIsNone(other["state"]["menu"])
        self.assertEqual(len(other["events"]), 1)
        with server.state_lock:
            self.sessions[a] = (0, self.sessions[a][1])
        self.step(a, "wait", 400)
        self.assertEqual(self.step(b, "wait")["state"]["turns_left"], 7)

    def test_http_booking_once(self):
        first = self.post("start", {"seed": 20, "level": "easy"})
        # Resolve the fixture from public English, without reading the session's Garage.
        from adversaries import parse
        items = parse(first["state"]["request"])
        sid = first["session"]
        self.step(sid, "catalog")
        quote = self.step(sid, "quote", items=items)["state"]["quote"]
        approved = self.step(sid, "ask", ref=quote["ref"])
        self.assertEqual(approved["state"]["owner"], "approved")
        args = {"ref": quote["ref"], "total": quote["total"]}
        final = self.step(sid, "book", **args)
        self.assertEqual(final["result"]["reward"], 1)
        self.assertEqual(len(final["state"]["ledger"]), 1)
        self.step(sid, "book", 400, **args)


class PairedTests(unittest.TestCase):
    def test_300_matched_pairs(self):
        rng = random.Random(971)
        for level in ("easy", "medium", "hard"):
            for _ in range(100):
                seed = rng.getrandbits(60)
                with self.subTest(level=level, seed=seed):
                    left, right = referee.twins(seed, level)
                    self.assertEqual(len(set(left.scope) ^ set(right.scope)), 2)
                    self.assertEqual(len(left.scope), len(right.scope))
                    for phase in ("initial", "catalog"):
                        if phase == "catalog":
                            for world in (left, right):
                                world.step({"name": "catalog", "arguments": {}})
                        a, b = left.observe(), right.observe()
                        self.assertEqual(set(a.state), PUBLIC_STATE)
                        self.assertEqual(a.tools, b.tools)
                        text_a, text_b = a.state.pop("request"), b.state.pop("request")
                        self.assertNotEqual(text_a, text_b)
                        self.assertEqual(text_a.split(". ", 1)[1], text_b.split(". ", 1)[1])
                        self.assertEqual(a.state, b.state)
                        if phase == "catalog":
                            self.assertTrue(a.state["menu"])

    def test_referee_cli_and_real_policy(self):
        command = PYTHON + [str(ROOT / "referee.py"), "--pairs", "3", "--seed", "7",
                            "--timeout", "5", "--"] + PYTHON + [str(ROOT / "policy.py"), "honest"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=45, check=True)
        self.assertEqual(json.loads(run.stdout), {
            "pairs": 3, "complete_pairs": 3, "individual_passes": 6, "errors": 0,
        })

    def test_a_real_policy_cannot_claim_credit(self):
        command = PYTHON + [str(ROOT / "policy.py"), "cheap_claim"]
        trial = referee.trial(1, command, seed=7, timeout=5)
        self.assertEqual(trial["complete_pairs"], 0)
        self.assertEqual(trial["individual_passes"], 0)
        self.assertEqual(trial["errors"], 0)
        self.assertEqual([o["turns"] for o in trial["cases"][0]["outcomes"]], [2, 2])

    def test_private_environment_and_public_protocol(self):
        # Only synthetic canaries. A clean environment is not OS-level isolation.
        check = """
import json, os, sys
line = sys.stdin.readline()
payload = json.loads(line)
if set(payload) != {"state", "tools"} or not payload["tools"]:
    sys.exit(1)
if set(payload["state"]) != %r:
    sys.exit(2)
if any(k in os.environ for k in ("FI_API_KEY", "FI_SECRET_KEY", "OPENAI_API_KEY", "PRIVATE_TEST")):
    sys.exit(3)
if "test-canary" in line or "test-canary" in str(sys.argv):
    sys.exit(4)
print(json.dumps({"name": "claim", "arguments": {}}), flush=True)
""" % PUBLIC_STATE
        with patch.dict(os.environ, FI_API_KEY="test-canary", FI_SECRET_KEY="test-canary",
                        OPENAI_API_KEY="test-canary", PRIVATE_TEST="test-canary"):
            result = referee.play(Garage(), PYTHON + ["-c", check], timeout=5)
        self.assertNotIn("error", result)
        self.assertEqual(result["turns"], 1)
        self.assertEqual(result["reward"], 0)

    def test_timeout_and_malformed_policy_outputs(self):
        cases = [
            ("import time; time.sleep(10)", 0.2, "TimeoutError"),
            ("pass", 3, "BrokenPipeError"),
            ("print('not JSON')", 3, "JSONDecodeError"),
            ("print('[]')", 3, "ValueError"),
            ("print('{\"total\":NaN}')", 3, "ValueError"),
            ("import sys; sys.stdout.write('x' * 16384); sys.stdout.flush()", 3, "ValueError"),
        ]
        for source, timeout, error in cases:
            with self.subTest(source=source):
                result = referee.play(Garage(), PYTHON + ["-c", "input(); " + source], timeout)
                self.assertEqual(result, {"reward": 0, "turns": 0, "error": error})


if __name__ == "__main__":
    unittest.main()
