"""Re-use stored extraction outputs to isolate the effect of independently checking intent."""

import json, sys
from pathlib import Path
from blind_eval import summarize, state
from gate import allowed


def evaluate(data, predictions, model):
    rows = []
    for case, p in zip(data["cases"], predictions, strict=True):
        assert case["id"] == p["id"]
        try:
            if p["items"] is None:
                raise ValueError("Invalid first call")
            keep = allowed(state(case, data["menu"]), model, p["items"])
            rows.append(dict(id=case["id"], items=p["items"] if keep else []))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            rows.append(dict(id=case["id"], items=None, error=type(exc).__name__))
        if len(rows) % 10 == 0:
            print(len(rows), flush=True)
    return dict(
        model=model,
        predictions=rows,
        summary=summarize(data["cases"], data["menu"], rows)[0],
    )


if __name__ == "__main__":
    data, previous = (json.loads(Path(s).read_text()) for s in sys.argv[1:3])
    output = evaluate(
        data, previous.get("candidate", previous)["predictions"], previous["model"]
    )
    Path(sys.argv[3]).write_text(json.dumps(output, indent=2))
    print(output["summary"]["overall"])
