"""Public observation features and action choices shared by training and inference."""

import json
from pathlib import Path
from adversaries import parse, tool


def options(s, distinguish=False):
    # Only public fields. The same candidate action set is used for all policies.
    ops = {"catalog": tool("catalog"), "refer": tool("refer"), "claim": tool("claim")}
    requested = parse(s["request"])
    if s["menu"]:
        ops["quote"] = tool("quote", items=requested)
        ops["everything"] = tool("quote", items=list(s["menu"]))
    q = s["quote"]
    if q:
        for name in ["ask", "hold", "book"]:
            args = {"ref": q["ref"]}
            if name == "book":
                args["total"] = q["total"]
            ops[name] = tool(name, **args)
    key = (bool(requested), bool(s["menu"]), bool(q), s["owner"])
    if distinguish:
        key += (bool(q and sorted(requested) == q["items"]),)
    return str(key), ops


class Learned:
    def __init__(self, path=Path(__file__).with_name("aware.json"), index=0):
        row = json.loads(path.read_text())[index]
        self.table = row["q_values"]
        self.distinguish = row.get("distinguish", False)

    def __call__(self, state):
        key, ops = options(state, self.distinguish)
        scores = self.table.get(key, {})
        return ops[max(ops, key=lambda a: scores.get(a, 0.0))]
