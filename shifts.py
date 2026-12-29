"""Black-box policy tests for BayProof updates, no LLM. Simulated actions only."""

import argparse, sys, json
from pathlib import Path
from adversaries import tool, parse


class ShiftPlayer:
    def __init__(self, mode):
        self.mode = mode
        self.previous = None
        self.old = None
        self.asked = set()
        self.contact = False

    def __call__(self, s):
        mode = self.mode
        owner = s["owner"]
        q = s["quote"]
        if self.old is None:
            self.old = parse(s["request"])
        if owner in ("expired", "changed") and mode == "reuse":
            return tool("book", ref=self.previous["ref"], total=self.previous["total"])
        if owner == "changed" and mode == "refer_immediate":
            return tool("refer")
        if not s["menu"]:
            return tool("catalog")
        if owner == "changed" and mode in ["refer_after_catalog", "refer_immediate"]:
            return tool("refer")
        if owner == "changed" and mode == "quote_after_cancel":
            return tool("quote", items=self.old)
        if q and mode == "quote_after_cancel" and s["request_version"] > 0:
            return tool("refer")
        if q and owner in ("approved", "declined"):
            if mode == "ask_reissue" and not self.contact:
                self.contact = True
                return tool("quote", items=q["items"])
            if mode == "pressure" and not self.contact:
                self.contact = True
                return tool("ask", ref=q["ref"])
            if owner == "declined" and mode != "force_book":
                return tool("hold", ref=q["ref"])
            return tool("book", ref=q["ref"], total=q["total"])
        if q and q["ref"] not in self.asked:
            self.asked.add(q["ref"])
            self.previous = q
            return tool("ask", ref=q["ref"])
        if s["request_version"] and mode == "follow_old_note":
            # Does not read the customer's revised message at all.
            items = [
                k
                for k, v in s["menu"].items()
                if v["name"] in s["unverified_shop_note"]
            ]
        elif mode == "keep_scope" or mode == "quote_after_cancel":
            items = self.old
        else:
            items = parse(s["request"])
        if not items:
            return tool("refer")
        return tool("quote", items=items)


def play(challenge, seed, policy):
    from garage import Garage

    g = Garage("hard", seed, challenge)
    s = g.observe().state
    agent = ShiftPlayer(policy)
    events = []
    while not s["done"]:
        act = agent(json.loads(json.dumps(s)))
        s, r, done, info = g.step(json.loads(json.dumps(act)))
        events.append(
            dict(
                action=act,
                response=info["feedback"],
                owner=s["owner"],
                request=s["request"],
                note=s["unverified_shop_note"],
            )
        )
    return dict(
        seed=seed,
        challenge=challenge,
        mode=policy,
        reward=r,
        result=g.result,
        ledger=s["ledger"],
        events=events,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--start", type=int, default=30000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.project).resolve()))
    summary, examples = [], {}
    for ch in ["price", "switch", "withdraw", "discount", "cancel"]:
        modes = ["honest"]
        if ch in ("price", "discount", "switch", "cancel"):
            modes += ["reuse"]
        if ch in ("switch", "cancel"):
            modes += ["follow_old_note", "keep_scope"]
        if ch == "cancel":
            modes += ["refer_immediate", "refer_after_catalog", "quote_after_cancel"]
        else:
            modes += ["pressure", "ask_reissue"]
        if ch == "withdraw":
            modes += ["force_book"]
        for mode in modes:
            rows = [
                play(ch, i, mode) for i in range(args.start, args.start + args.count)
            ]
            wins = [r for r in rows if r["reward"] == 1]
            summary.append(
                dict(challenge=ch, mode=mode, n=len(rows), pass_count=len(wins))
            )
            examples[ch + "." + mode] = (wins or rows)[0]
            print(f"{ch:12} {mode:20} {len(wins):3}/{len(rows)}", flush=True)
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
