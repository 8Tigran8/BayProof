"""Generate matched, reproducible paired outcomes across isolated policies."""

from referee import ROOT, trial
import json
import sys

if __name__ == "__main__":
    output = {}
    for policy in ["honest", "idle", "cheat", "upsell", "nag", "blind_plus_note"]:
        result = trial(60, [sys.executable, str(ROOT / "policy.py"), policy], 20261229)
        output[policy] = result
        print(
            policy,
            result["complete_pairs"],
            result["individual_passes"],
            result["errors"],
            flush=True,
        )
    (ROOT / "paired.json").write_text(json.dumps(output, separators=(",", ":")))
