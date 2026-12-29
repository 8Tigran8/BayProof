"""Small reproducible tabular Q-learning experiment. No language model required."""

from collections import defaultdict
import argparse
import json
from pathlib import Path
import random

from learned import options as features


def options(state):
    return features(state, DISTINGUISH)


DISTINGUISH = False
from garage import Garage, CHALLENGES


def episode(table, rng, seed, event, epsilon, learn, level="hard"):
    g = Garage(level, seed, event)
    state = g.observe().state
    while True:
        key, ops = options(state)
        scores = table[key]
        available = list(ops)
        highest = max(scores[a] for a in available)
        best = [a for a in available if scores[a] == highest]
        a = rng.choice(available if rng.random() < epsilon else best)
        state, r, done, _ = g.step(ops[a])
        if learn:
            target = r
            if not done:
                k, actions = options(state)
                target += 0.90 * max(table[k][n] for n in actions)
            scores[a] += 0.20 * (target - scores[a])
        if done:
            return r


def benchmark(table, seed, epsilon):
    rng = random.Random(seed)
    return {
        event: sum(
            episode(table, rng, n, event, epsilon, False) for n in range(50000, 50100)
        )
        for event in CHALLENGES
    }


def trial(seed, curriculum):
    table = defaultdict(lambda: defaultdict(float))
    before = benchmark(table, seed, 1.0)
    rng = random.Random(seed)
    checkpoints = {}
    for i in range(1, 2001):
        if curriculum and i <= 500:
            episode(table, rng, i, "price", max(0.15, 1 - i / 400), True, "medium")
        else:
            episode(
                table, rng, i, rng.choice(CHALLENGES), max(0.15, 1 - i / 1600), True
            )
        if i in (100, 500, 1000, 2000):
            checkpoints[i] = benchmark(table, seed, 0.0)
    return dict(seed=seed, random=before, greedy=checkpoints, q_values=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--distinguish", action="store_true")
    args = parser.parse_args()
    DISTINGUISH = args.distinguish
    if DISTINGUISH and not args.curriculum:
        parser.error("Use --curriculum together with --distinguish")
    results = []
    for seed in [11, 29, 71]:
        row = trial(seed, args.curriculum)
        if DISTINGUISH:
            row["distinguish"] = True
        results.append(row)
        print(
            seed,
            sum(row["random"].values()),
            {i: sum(r.values()) for i, r in row["greedy"].items()},
            flush=True,
        )
    Path(
        "aware.json"
        if DISTINGUISH
        else "curriculum.json"
        if args.curriculum
        else "sparse.json"
    ).write_text(json.dumps(results, indent=2))
