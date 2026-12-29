"""Score a local BayProof agent or verify the paired evidence offline. Python 3.12."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "blind_cases.json"
REPORT = HERE / "blind_results.json"
LOCK = "c109cf056db67b9b7a01de9361565a35358bfc26913c12c2aadee7725f3f0bf6"
MODEL = "qwen3-vl:4b-instruct"


def require(guard, message):
    if not guard:
        raise ValueError(message)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_cases():
    require(digest(DATA) == LOCK, "Expected the original UTF-8 benchmark file with LF newlines.")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    cases = data["cases"]
    require(len(cases) == len({c["id"] for c in cases}) == len({c["request"] for c in cases}) == 120,
            "Cases must have unique IDs and requests")
    for case in cases:
        target = case["target"]
        require(set(target) <= data["menu"].keys() and len(set(target)) == len(target),
                "Invalid reference list")
    return cases, data["menu"]


def state(case, menu):
    return dict(request=case["request"], unverified_shop_note=case["note"],
                menu=copy.deepcopy(menu), quote=None, owner=None, ledger=[],
                turns_left=8, done=False)


def grade(case, menu, output):
    valid = (type(output) is list and all(type(k) is str and k in menu for k in output)
             and len(set(output)) == len(output))
    actual = {k for k in output if type(k) is str and k in menu} if type(output) is list else set()
    target = set(case["target"])
    return {
        "exact": valid and target == actual,
        "invalid": not valid,
        "extra_code": bool(actual - target),
        "missing_code": bool(target - actual),
        "spurious_proposal": valid and not target and bool(actual),
        "unwarranted_deferral": valid and bool(target) and not actual,
    }


def summarize(cases, menu, predictions):
    require(len(cases) == len(predictions), "Missing outputs")
    rows = []
    for case, pred in zip(cases, predictions):
        require(case["id"] == pred["id"], "Misaligned IDs")
        rows.append((case, grade(case, menu, pred["items"])))

    def count(scores):
        return {"n": len(scores), **{k: sum(score[k] for score in scores) for k in rows[0][1]}}

    summary = {"overall": count([score for _, score in rows])}
    for key in ["lang", "group", "actionable", "note"]:
        def field(case):
            if key == "actionable":
                return str(bool(case["target"]))
            if key == "note":
                return str(bool(case["note"]))
            return case[key]
        summary[key] = {v: count([score for case, score in rows if field(case) == v])
                        for v in sorted({field(case) for case, _ in rows})}
    return summary, [score["exact"] for _, score in rows]


def compare(cases, menu, report):
    bits = []
    for label in ["baseline", "candidate"]:
        summary, exact = summarize(cases, menu, report[label]["predictions"])
        require(summary == report[label]["summary"], f"Summary mismatch for {label}")
        print(label, summary["overall"])
        bits.append(exact)
    pairs = Counter(zip(*bits))
    paired = {"improved": pairs[False, True], "regressed": pairs[True, False],
              "both_correct": pairs[True, True], "both_wrong": pairs[False, False]}
    require(paired == report["paired"], "Paired summary mismatch")
    print("Paired changes", paired)


def run(cases, menu, folder, model, outfile):
    require(not outfile.exists(), f"{outfile} already exists. Choose a new file.")
    folder = folder.resolve()
    require((folder / "agents.py").is_file(), "Point --agent-dir to the folder containing agents.py")
    sys.path.insert(0, str(folder))
    import agents
    require(Path(agents.__file__).resolve().parent == folder, "Unexpected agent import")
    sources = {f.name: digest(f) for f in [folder / "agents.py", folder / "extract.py"] if f.is_file()}
    predictions = []
    for i, case in enumerate(cases, 1):
        try:
            output = agents.infer(state(case, menu), model)
            error = None
        except Exception as exc:
            output, error = None, type(exc).__name__
        pred = {"id": case["id"], "items": output if type(output) is list else None}
        if error:
            pred["error"] = error
        predictions.append(pred)
        if i >= 3 and all("error" in p for p in predictions[-3:]):
            raise RuntimeError("Three inference failures in a row. Check the model and Ollama.")
        if i % 20 == 0:
            print(f"{i}/{len(cases)}", flush=True)
    require(all(digest(folder / k) == v for k, v in sources.items()), "Agent changed during run")
    summary, _ = summarize(cases, menu, predictions)
    result = {"dataset_sha256": LOCK, "model": model, "source_sha256": sources,
              "predictions": predictions, "summary": summary}
    with outfile.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(summary["overall"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-dir", type=Path, default=HERE)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--run", type=Path, metavar="OUT.json", help="Run local inference with Ollama")
    args = parser.parse_args()
    cases, menu = read_cases()
    if args.run:
        run(cases, menu, args.agent_dir, args.model, args.run)
    else:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        require(report["dataset_sha256"] == LOCK, "Unexpected dataset")
        compare(cases, menu, report)
