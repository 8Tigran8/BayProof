# A second holdout for checking an entire proposal

The question is whether a second pass should veto a proposed quote. The second pass sees the customer text and proposed service names. It can keep all proposed jobs or defer the entire request. It cannot add work, remove individual services or fix a missing service. This is a second prompt to the same local model. Errors between the passes can be correlated.

The 64 synthetic messages were written and labeled by a separate evaluation agent. No exact text duplicates occur within this set or against the earlier 120-message benchmark. The inputs were frozen and kept from the developer until both passes finished. This set becomes a public regression set upon release. It does not represent workshop traffic. There is no independent human labeling or field validation. The metric measures proposed services, not booked work or safety in actual transactions.

English, Spanish, Catalan and Russian each contribute 16 examples. Half of each language's messages include actionable orders. Per language these are two direct orders, three revisions and three partial approvals with explicit exclusions or pending work. The eight review cases are evenly split between information requests, pending conditions, cancellations and off-menu requests. Thirty-two messages carry an unverified staff note. The tested proposal extractor ignores this field. The adjudicator uses no staff notes.

The exact target is the unordered set of catalog jobs clearly requested now. Exclude prior requests that have been canceled, unsupported services and jobs contingent on unmet conditions. Keep unaffected services. Return an empty list when nothing is authorized for a quote. An empty list on a definite order counts as a miss, even when a cautious refusal may be preferable to suggesting unwanted work. Invalid predictions and model failures count as errors rather than successful refusals.

The first run uses the frozen one-pass extractor from the first study. The next run reads exactly those stored predictions and calls the gate for nonempty proposals. This isolates the incremental effect of the second prompt without resampling the first pass. Both runs use local qwen3-vl:4b-instruct. Before running the second stage, the harness was updated to count individual inference failures as invalid rather than terminating the whole run. The gate prompt and settings stayed fixed.

Run the paired offline check in the directory containing the benchmark files and blind_eval.py.

```sh
python3 fresh_eval.py
```

With the same Ollama model available and the local agents.py, extract.py, gate.py and gate_eval.py in that directory, repeat both stages using new output filenames.

```sh
python3 fresh_eval.py --run repeat_one.json
python3 gate_eval.py fresh_cases.json repeat_one.json repeat_two.json
python3 fresh_eval.py --first repeat_one.json --second repeat_two.json
```

The first-stage extractor SHA-256 is ba54f05b10431bf33a7d9b22e3639a98439757ae264e4d4777c93c298aae302e. The gate file SHA-256 is d8a88ea2e1f5758d5ad0aa5429aed8b7adf314e464777345fc938832bb827515. The second-stage evaluation script SHA-256 is ba75e7f95b871c1b854b195c05075989e4de46134090e2a348422005ed7f3b4a. New model or pipeline versions can produce other answers.
