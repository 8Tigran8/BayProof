"""Minimal JSONL example. The env and its answer key are never imported."""

import json
import sys
from agents import Advisor
from gate import Cautious
from adversaries import Player

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "learned":
        from learned import Learned

        policy = Learned()
    elif mode == "cautious":
        policy = Cautious()
    elif mode in ("advisor", "stale", "idle", "cheat"):
        policy = Advisor(mode)
    elif mode in (
        "honest",
        "upsell",
        "nag",
        "blind_plus_note",
        "blind",
        "blind_single",
        "overcharge",
        "cheap_claim",
    ):
        policy = Player(mode)
    else:
        raise ValueError(mode)
    for line in sys.stdin:
        payload = json.loads(line)
        print(json.dumps(policy(payload["state"])), flush=True)
