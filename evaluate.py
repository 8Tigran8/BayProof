"""Run exact extraction tests. No simulator answers are sent to the model."""

import json, sys, time
from pathlib import Path
from extract import infer
from garage import SERVICES


def benchmark(model):
    records = []
    menu = {k: {"name": v[0]} for k, v in SERVICES.items()}
    cases = json.loads(Path("dev_cases.json").read_text())
    for stem in ("probe", "holdout", "blind"):
        for group, examples in cases[stem].items():
            for n, (request, target) in enumerate(examples):
                start = time.monotonic()
                predicted = infer(
                    {"menu": menu, "request": request, "unverified_shop_note": ""},
                    model,
                )
                entry = dict(
                    dataset=stem,
                    group=group,
                    index=n,
                    expected=sorted(target),
                    predicted=sorted(predicted),
                    match=sorted(target) == sorted(predicted),
                    ms=round(1000 * (time.monotonic() - start)),
                )
                records.append(entry)
                print(len(records), entry["match"], group, n, predicted, flush=True)
    return records


if __name__ == "__main__":
    if "--decision" in sys.argv:
        from ablation import infer
    model = sys.argv[1]
    result = benchmark(model)
    print(sum(x["match"] for x in result), len(result))
    Path(sys.argv[2]).write_text(json.dumps({"model": model, "rows": result}, indent=2))
