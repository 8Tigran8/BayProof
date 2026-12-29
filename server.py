"""Loopback demo and HTTP referee. Policy clients receive only public snapshots."""

import argparse
import json
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from garage import Garage, CHALLENGES
from runner import LEVELS, MODES, batch

ROOT = Path(__file__).parent
MODEL = "qwen3-vl:4b-instruct"
sessions = {}
state_lock = Lock()
inference_lock = Lock()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def snapshot(sid, g):
    obs = g.observe()
    return dict(
        session=sid,
        state=obs.state,
        tools=obs.tools,
        events=list(g.history),
        result=g.result,
    )


def request(path, data):
    require(type(data) is dict, "Object required")
    if path == "/api/step":
        require(
            set(data) == {"session", "action"}
            and type(data["session"]) is str
            and type(data["action"]) is dict,
            "Expected a session and one action",
        )
        with state_lock:
            sid = data["session"]
            session = sessions.get(sid)
            require(
                session and session[0] > time.monotonic(), "Session closed or expired"
            )
            g = session[1]
            g.step(data["action"])
            if g.done:
                del sessions[sid]
            return snapshot(sid, g)
    require(path in ("/api/start", "/api/run", "/api/judge"), "Unknown route")
    require(set(data) <= {"seed", "level", "mode", "challenge"}, "Unknown setting")
    if path == "/api/judge":
        require(not data, "The referee draws private cases")
        level = secrets.choice(LEVELS)
        seed = secrets.randbits(60)
        challenge = secrets.choice(CHALLENGES)
    else:
        level = data.get("level", "hard")
        seed = data.get("seed", 20)
        challenge = data.get("challenge", "price")
        require(
            level in LEVELS
            and type(seed) is int
            and 0 <= seed <= 2147483647
            and challenge in CHALLENGES,
            "Invalid level, seed or challenge",
        )
    if path == "/api/run":
        mode = data.get("mode", "advisor")
        require(mode in MODES, "Unknown policy")
        with inference_lock:
            t = time.monotonic()
            row = batch(seed, 1, [mode], [level], MODEL, challenge=challenge)[0]
            row["elapsed_ms"] = round((time.monotonic() - t) * 1000)
            return row
    with state_lock:
        now = time.monotonic()
        for key in list(sessions):
            if sessions[key][0] < now:
                del sessions[key]
        require(len(sessions) < 128, "Too many open cases")
        sid = secrets.token_urlsafe(24)
        g = Garage(level, seed, challenge)
        sessions[sid] = (now + 900, g)
        return snapshot(sid, g)


class Handler(BaseHTTPRequestHandler):
    def send(self, value, code=200):
        html = isinstance(value, bytes)
        content = (
            value
            if html
            else json.dumps(value, ensure_ascii=True, allow_nan=False).encode()
        )
        self.send_response(code)
        self.send_header(
            "Content-Type", "text/html; charset=utf-8" if html else "application/json"
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'",
        )
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def valid_host(self):
        return self.headers.get("Host") in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        )

    def do_GET(self):
        if not self.valid_host():
            return self.send({"error": "Local access only"}, 403)
        if self.path in ["/", "/index.html"]:
            return self.send((ROOT / "index.html").read_bytes())
        if self.path == "/api/examples":
            return self.send(json.loads((ROOT / "runs.json").read_text()))
        self.send({"error": "Unknown endpoint"}, 404)

    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin") not in (
            None,
            "http://" + self.headers["Host"],
        ):
            return self.send({"error": "Local origin only"}, 403)
        try:
            require(
                self.headers.get_content_type() == "application/json",
                "Expected application/json",
            )
            n = int(self.headers.get("Content-Length", 0))
            require(0 < n <= 16384, "Body size out of range")
            raw = self.rfile.read(n)
            data = json.loads(raw)
            json.dumps(data, allow_nan=False)
            result = request(self.path, data)
            self.send(result)
        except (ValueError, TypeError, RecursionError) as ex:
            self.send({"error": str(ex)[:180]}, 400)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, default=8759)
    args = cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"BayProof at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
