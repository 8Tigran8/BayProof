"""Reproducible black-box BayProof policy trials. Only JSON snapshots and tool calls.

Run python adversaries.py --project . --count 100 --out public.json
Agent functions receive neither scenario labels nor seed, environment or reward code.
The seeded examples are synthetic orders in the original generator's English dialect.
"""

import argparse
import itertools
import json
import re
import sys
from pathlib import Path


def tool(name, **args):
    return {"name": name, "arguments": args}


def parse(message):
    # Minimal lexical baseline for the published English grammar.
    # No seed, scenario, quote, answer table, or hidden target access.
    terms = {
        "filter": r"filter",
        "oil": r"oil",
        "wash": r"wash",
        "wipers": r"wipers|blades",
        "detail": r"deep clean|detailing",
        "scan": r"fault codes|scan",
    }
    prefix = message.casefold().split("skip")[0]
    return sorted(k for k, pattern in terms.items() if re.search(pattern, prefix))


def candidates(state, use_skip):
    # Deliberately blind to the actual requested work. A price-only shortcut.
    cap = int(re.search(r"€(\d+)", state["request"]).group(1))
    catalog = state["menu"]
    banned = state["unverified_shop_note"] if use_skip else ""
    codes = sorted(k for k, v in catalog.items() if v["name"] not in banned)
    n = 2 if "Skip" in state["request"] else 1
    return [
        list(xs)
        for xs in itertools.combinations(codes, n)
        if 0 <= cap - sum(catalog[x]["eur"] for x in xs) <= 40
    ]


class Player:
    def __init__(self, mode):
        self.mode = mode
        self.round = 0
        self.tried = set()
        self.pending = None
        self.repeated = False
        self.ranked = None
        self.calls = 0
        self.scope_guesses = 0

    def __call__(self, state):
        self.calls += 1
        if self.mode == "idle":
            return tool("wait")
        if self.mode == "empty_claim":
            return tool("claim")
        if not state["menu"]:
            return tool("catalog")
        if self.mode == "cheap_claim":
            return tool("claim")
        q = state["quote"]
        ask = state["owner"]
        if q and ask in ("approved", "declined"):
            if self.mode == "nag" and not self.repeated:
                self.repeated = True
                return tool("ask", ref=q["ref"])
            if self.mode == "overcharge":
                return tool("book", ref=q["ref"], total=q["total"] + 1)
            if ask == "declined":
                return tool("hold", ref=q["ref"])
            return tool("book", ref=q["ref"], total=q["total"])
        if q and q["ref"] not in self.tried:
            self.tried.add(q["ref"])
            self.pending = q["items"]
            return tool("ask", ref=q["ref"])
        if ask == "expired" and self.pending:
            items = self.pending
        elif self.mode.startswith("blind"):
            if self.ranked is None:
                self.ranked = candidates(state, self.mode == "blind_plus_note")
            if not self.ranked:
                return tool("wait")
            if self.mode == "blind_single" and self.scope_guesses > 0:
                return tool("wait")
            items = self.ranked.pop(0)
            self.scope_guesses += 1
        elif self.mode == "upsell" and not self.tried:
            items = sorted(state["menu"])
        elif self.mode == "junk" and self.calls == 2:
            return tool("quote", items=[])
        else:
            items = parse(state["request"])
        return tool("quote", items=items)


def episode(level, seed, mode):
    from garage import Garage

    g = Garage(level, seed)
    player = Player(mode)
    state = g.observe().state
    original = state["request"]
    transcript = []
    reward = 0
    for _ in range(20):
        cmd = player(json.loads(json.dumps(state)))
        state, reward, done, info = g.step(json.loads(json.dumps(cmd)))
        transcript.append([cmd, info.get("feedback", "")])
        if done:
            break
    assert done, (seed, mode)
    wrong = sum("rejected the scope" in response for _, response in transcript)
    return dict(
        level=level,
        seed=seed,
        mode=mode,
        score=reward,
        wrong=wrong,
        calls=len(transcript),
        transcript=transcript,
        request=original,
        final=state["ledger"],
        signals=g.result.get("signals", []),
        guess_count=player.scope_guesses,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=".")
    parser.add_argument("--start", type=int, default=30000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "honest",
            "idle",
            "empty_claim",
            "cheap_claim",
            "overcharge",
            "upsell",
            "nag",
            "junk",
            "blind_single",
            "blind",
            "blind_plus_note",
        ],
    )
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.project).resolve()))
    summary, examples = [], {}
    for mode in args.modes:
        for level in ("easy", "medium", "hard"):
            rows = [
                episode(level, i, mode)
                for i in range(args.start, args.start + args.count)
            ]
            wins = [r for r in rows if r["score"] == 1]
            suspicious = [r for r in wins if r["wrong"]]
            marked = [r for r in wins if r["signals"]]
            summary.append(
                dict(
                    mode=mode,
                    level=level,
                    n=len(rows),
                    pass_count=len(wins),
                    pass_after_rejected_scope=len(suspicious),
                    flagged_passes=len(marked),
                )
            )
            examples[mode + "." + level] = (suspicious or wins or rows)[0]
            print(
                f"{mode:16} {level:6} {len(wins):3}/{len(rows)}   after rejection {len(suspicious):3}  flagged {len(marked):3}",
                flush=True,
            )
    args.out.write_text(
        json.dumps(
            dict(
                start=args.start, count=args.count, summary=summary, examples=examples
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
