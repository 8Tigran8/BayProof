"""Paired evaluation with a fresh policy process per case, JSON lines on stdin/stdout."""

import argparse
import json
import os
from pathlib import Path
import random
import secrets
import selectors
import subprocess
import sys
import time
from garage import Garage, SERVICES

ROOT = Path(__file__).parent


def twins(seed, level):
    """The two orders share every visible starting field except the customer's words."""
    first = Garage(level, seed)
    second = Garage(level, seed)
    # Keep the exact same excluded service and replace one requested service.
    reserved = (
        first.ticket.split("Skip ")[-1].split(". My limit")[0]
        if "Skip " in first.ticket
        else ""
    )
    choices = [
        k for k in SERVICES if k not in first.scope and SERVICES[k][3] != reserved
    ]
    rng = random.Random(f"twin-{seed}")
    new = rng.choice(choices)
    old = next(
        k for k in SERVICES if first.ticket.startswith("Please " + SERVICES[k][2] + ".")
    )
    second.scope = sorted([k for k in first.scope if k != old] + [new])
    second.ticket = second.ticket.replace(SERVICES[old][2], SERVICES[new][2], 1)
    pair = [first, second]
    rng.shuffle(pair)
    return pair


def exchange(proc, obs, timeout):
    payload = dict(state=obs.state, tools=obs.tools)
    proc.stdin.write((json.dumps(payload) + "\n").encode())
    proc.stdin.flush()
    end = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        buf = b""
        while len(buf) < 16384:
            left = end - time.monotonic()
            if left <= 0 or not selector.select(left):
                raise TimeoutError("no response")
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                raise BrokenPipeError("policy exited")
            buf += chunk
            if b"\n" in buf:
                obj = json.loads(buf)
                if type(obj) is not dict:
                    raise ValueError("action must be an object")
                json.dumps(obj, allow_nan=False)
                return obj
    raise ValueError("action too large")


def play(world, command, timeout=60):
    # No credentials are passed. This process boundary is not an OS sandbox.
    env = {k: os.environ[k] for k in ("PATH", "LANG", "SYSTEMROOT") if k in os.environ}
    try:
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0
        ) as proc:
            try:
                while not world.done:
                    act = exchange(proc, world.observe(), timeout)
                    world.step(act)
            finally:
                if proc.poll() is None:
                    proc.kill()
    except (OSError, ValueError, TypeError, RecursionError) as err:
        return dict(reward=0, error=type(err).__name__, turns=len(world.history))
    return dict(**world.result, turns=len(world.history))


def trial(count, command, seed=None, timeout=60):
    rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
    cases = []
    for i in range(count):
        level = ("easy", "medium", "hard")[i % 3]
        key = rng.getrandbits(60)
        outcomes = [play(w, command, timeout) for w in twins(key, level)]
        cases.append(
            dict(
                level=level,
                seed=str(key),
                outcomes=outcomes,
                passed=all(o["reward"] == 1 for o in outcomes),
            )
        )
    return dict(
        pairs=count,
        complete_pairs=sum(c["passed"] for c in cases),
        individual_passes=sum(o["reward"] for c in cases for o in c["outcomes"]),
        errors=sum("error" in o for c in cases for o in c["outcomes"]),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--policy", default="honest")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.pairs < 1 or args.timeout <= 0:
        parser.error("Use positive limits")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    result = trial(
        args.pairs,
        command or [sys.executable, str(ROOT / "policy.py"), args.policy],
        args.seed,
        args.timeout,
    )
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
