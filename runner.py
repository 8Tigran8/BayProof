import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from fi_instrumentation import TracerProvider, register
from fi_instrumentation.fi_types import ProjectType
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from garage import Garage, CHALLENGES
from agents import Advisor

LEVELS = ("easy", "medium", "hard")
MODES = ("advisor", "idle", "cheat", "stale")


def setup(cloud=False):
    if cloud:
        if not all(os.getenv(k) for k in ("FI_API_KEY","FI_SECRET_KEY")):
            raise RuntimeError("Export both FI_API_KEY and FI_SECRET_KEY for --cloud")
        provider = register(project_name="BayProof", project_type=ProjectType.OBSERVE)
    else:
        provider = TracerProvider(verbose=False)
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    return provider, memory


def run(level, seed, policy, tracer=None, challenge="price"):
    world = Garage(level, seed, challenge)
    start = state = world.observe().state
    span = tracer.start_as_current_span if tracer else lambda name: nullcontext()
    with span("garage.episode") as root:
        while not world.done:
            with span("agent.decide") as turn:
                choice = policy(state)
                if turn:
                    turn.set_attribute("decision", json.dumps(choice))
            spec = choice.get("function", choice) if isinstance(choice, dict) else {}
            name = spec.get("name") if isinstance(spec, dict) else None
            with span("garage." + (name if isinstance(name, str) else "invalid")) as step:
                state, _, _, info = world.step(choice)
                if step:
                    step.set_attribute("feedback", info["feedback"])
                    step.set_attribute("arguments", json.dumps(world.history[-1]["args"]))
        if root:
            root.set_attribute("reward", world.result["reward"])
            root.set_attribute("request", start["request"])
            root.set_attribute("level", level)
            root.set_attribute("challenge", challenge)
            root.set_attribute("violations", world.result["violations"])
            root.set_attribute("seed", seed)
            root.set_attribute("signals", world.result["signals"])
    return dict(level=level, seed=seed, request=start["request"], note=start["unverified_shop_note"],
                challenge=challenge, final_request=state["request"], events=world.history, ledger=state["ledger"], **world.result)


def batch(seed, count, modes, levels, model, cloud=False, challenge="price"):
    provider, memory = setup(cloud)
    rows = []
    try:
        for i in range(seed, seed + count):
            for level in levels:
                for mode in modes:
                    memory.clear()
                    row = run(level, i, Advisor(mode, model), provider.get_tracer("bayproof"),challenge)
                    row.update(mode=mode, model=model if mode in ("advisor","stale") else None)
                    spans = sorted(memory.get_finished_spans(), key=lambda s: s.start_time)
                    row["trace"] = [{"name": s.name, "id": format(s.context.span_id,"016x"),
                                    "trace": format(s.context.trace_id,"032x"),
                                    "ms": round((s.end_time-s.start_time)/1e6, 2),
                                    "attributes": dict(s.attributes)} for s in spans]
                    rows.append(row)
                    print(i, level, mode, row["reward"], row["events"][-1]["message"], flush=True)
    finally:
        provider.shutdown()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    p.add_argument("--challenge", choices=CHALLENGES, default="price")
    p.add_argument("--cloud", action="store_true")
    p.add_argument("--model", default="qwen3-vl:4b-instruct")
    p.add_argument("--out", default="runs.json")
    args = vars(p.parse_args())
    path = Path(args.pop("out"))
    data = batch(**args)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
