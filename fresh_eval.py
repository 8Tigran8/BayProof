"""Recompute both published 64-message summaries offline or repeat the first pass."""
import argparse
import json
from pathlib import Path
from blind_eval import MODEL, digest, require, run, summarize

HERE = Path(__file__).resolve().parent
LOCK = "f645ce1c4b88f3ea09f105252c32fa50482cbf8c162fee0b3afdce739fb4e8d0"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(data, first, second):
    require(first["model"] == second["model"], "Different models")
    cases, menu = data["cases"], data["menu"]
    require(len(cases) == len({row["request"] for row in cases}) == 64, "Different input set")
    require(sum(bool(c["target"]) for c in cases) == 32, "Unexpected label balance")
    exact = []
    for label, obj in (("one pass", first), ("two passes", second)):
        summary, bits = summarize(cases, menu, obj["predictions"])
        require(obj["summary"] == summary, "Stored scores do not match predictions")
        exact.append(bits)
        print(label, summary["overall"])
        print("  With orders", summary["actionable"]["True"])
        print("  Without orders", summary["actionable"]["False"])
    for a, b in zip(first["predictions"], second["predictions"], strict=True):
        require(a["id"] == b["id"], "Different case order")
        require(b["items"] is None or b["items"] == [] or a["items"] == b["items"],
                "The second pass must only keep or defer the entire proposal")
    print("Improved", sum(not x and y for x, y in zip(*exact)))
    print("Regressed", sum(x and not y for x, y in zip(*exact)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Run the current first pass with Ollama and save to a new file")
    parser.add_argument("--first", type=Path, default=HERE / "fresh_one.json")
    parser.add_argument("--second", type=Path, default=HERE / "fresh_two.json")
    args = parser.parse_args()
    file = HERE / "fresh_cases.json"
    require(digest(file) == LOCK, "Expected unchanged v2 input file with LF newlines")
    data = load(file)
    if args.run:
        run(data["cases"], data["menu"], HERE, MODEL, args.run)
        # blind_eval.run uses its own dataset constant. Record the v2 digest here.
        generated = load(args.run)
        generated["dataset_sha256"] = LOCK
        args.run.write_text(json.dumps(generated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        verify(data, load(args.first), load(args.second))
