"""Final deterministic evaluation on a new range, using each saved checkpoint."""

import json
from pathlib import Path
from garage import Garage, CHALLENGES
from learned import Learned


def evaluate(path, index):
    policy = Learned(path, index)
    totals = {}
    for event in CHALLENGES:
        passed = 0
        for n in range(92300, 92400):
            env = Garage("hard", n, event)
            while not env.done:
                env.step(policy(env.observe().state))
            passed += env.result["reward"]
        totals[event] = passed
    return totals


if __name__ == "__main__":
    report = {}
    for name in ["sparse", "curriculum", "aware"]:
        report[name] = [evaluate(Path(name + ".json"), i) for i in range(3)]
        print(name, [sum(x.values()) for x in report[name]], flush=True)
    Path("transfer.json").write_text(json.dumps(report, indent=2))
