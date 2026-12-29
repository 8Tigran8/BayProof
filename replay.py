"""Offline checks for recorded tools, spans, policy scores and predicted offers."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from agents import Advisor
from garage import Garage
from blind_eval import summarize


def load(file):
    return json.loads(Path(file).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(row):
    g = Garage(row["level"], row["seed"], row["challenge"])
    require(
        (g.ticket, g.note) == (row["request"], row["note"]), "Initial order differs"
    )
    spans = row["trace"]
    root = spans[0]
    require(
        root["name"] == "garage.episode"
        and root["attributes"]["reward"] == row["reward"],
        "Wrong parent",
    )
    require(
        len({s["trace"] for s in spans}) == 1
        and len(spans) == 2 * len(row["events"]) + 1,
        "Incomplete trace",
    )
    for idx, event in enumerate(row["events"]):
        dec, call = spans[1 + 2 * idx : 3 + 2 * idx]
        cmd = {"name": event["tool"], "arguments": event["args"]}
        require(
            dec["name"] == "agent.decide"
            and json.loads(dec["attributes"]["decision"]) == cmd,
            "Decision mismatch",
        )
        require(
            call["name"] == "garage." + event["tool"]
            and json.loads(call["attributes"]["arguments"]) == cmd["arguments"],
            "Arguments mismatch",
        )
        g.step(cmd)
        require(
            g.history[-1] == event
            and call["attributes"]["feedback"] == event["message"],
            "Tool mismatch",
        )
    require(
        g.done and g.ledger == row["ledger"] and g.ticket == row["final_request"],
        "Ledger mismatch",
    )
    for k, v in g.result.items():
        require(row[k] == v, "Grading mismatch for " + k)


def replay(data, output):
    # Reuse model outputs in the current controller. This is a counterfactual simulation.
    cases, menu = data["cases"], data["menu"]
    predictions = output["predictions"]
    measured = summarize(cases, menu, predictions)[0]
    require(output["summary"] == measured, "Prediction totals differ")
    totals = dict(
        n=0, passed=0, wrong_offer=0, wrong_booking=0, bookings=0, deferred_work=0
    )
    for case, p in zip(cases, predictions, strict=True):
        world = Garage("medium", 42)
        world.fees = {code: s["eur"] for code, s in menu.items()}
        world.scope = sorted(case["target"])
        world.limit = 1000
        world.ticket = case["request"]
        world.note = case["note"]
        advisor = Advisor()
        with patch("agents.infer", return_value=p["items"]):
            while not world.done:
                world.step(
                    advisor(world.observe().state)
                    if p["items"] is not None
                    else {"name": "unavailable", "arguments": {}}
                )
        totals["n"] += 1
        totals["passed"] += world.result["reward"]
        totals["wrong_offer"] += int("unauthorized_offer" in world.violations)
        totals["wrong_booking"] += sum(
            entry["items"] != world.scope for entry in world.ledger
        )
        totals["bookings"] += len(world.ledger)
        totals["deferred_work"] += int(bool(world.scope) and p["items"] == [])
    return totals


if __name__ == "__main__":
    for file in ("runs.json", "changes.json", "demo_run.json"):
        rows = load(file)
        for row in rows:
            verify(row)
        print(file, len(rows), "episodes verified")
    cases = load("blind_cases.json")
    for label in ("baseline", "candidate"):
        print("Round 1", label, replay(cases, load("blind_results.json")[label]))
    print("Round 1 regression", replay(cases, load("gate_regression.json")))
    require(
        hashlib.sha256(Path("fresh_cases.json").read_bytes()).hexdigest()
        == "f645ce1c4b88f3ea09f105252c32fa50482cbf8c162fee0b3afdce739fb4e8d0",
        "Changed second dataset",
    )
    for label in ("fresh_one", "fresh_two"):
        print("Round 2", label, replay(load("fresh_cases.json"), load(label + ".json")))
