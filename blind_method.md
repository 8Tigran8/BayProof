# BayProof scope extraction test

This benchmark measures one decision. Given the customer's text, what work should the service advisor include in a quote? This test stops before quote generation, approval, booking and reward. An extra proposed service is a model error. It does not imply a customer was actually charged.

## Evaluate the recorded predictions offline

From the directory containing all four benchmark files, run the following command using Python 3.12. It uses only the standard library.

```sh
python3 blind_eval.py
```

The verifier checks the dataset digest and example identifiers, recomputes every metric from the two sets of predictions and compares the paired counts with the saved summaries. It does not contact a model or API. The verifier checks internal consistency. It cannot authenticate a model execution.

## Run new predictions

Start Ollama locally. The script calls the agent in the same folder by default. If needed, use `--agent-dir` to point to a separate checkout with the desired `agents.py` and its dependencies.

```sh
ollama pull qwen3-vl:4b-instruct
python3 blind_eval.py --run fresh_candidate.json
```

To reproduce the original extractor, use a checkout of the public baseline. This test needs only its standalone `agents.py` file.

```sh
git worktree add --detach ../bayproof-baseline db696028032182369690ad32b0a8413bea38cbcc
python3 blind_eval.py --agent-dir ../bayproof-baseline --run fresh_baseline.json
```

Use a fresh output filename on each run. Each standalone result includes source checksums, outputs and counts. Check the source file digests against `blind_results.json` before comparing. Both versions ran locally on Qwen3-VL 4B Instruct with Ollama 0.40.26. The baseline uses temperature zero, a maximum of 90 generated tokens and a schema that requires at least one service. The candidate uses temperature zero, seed 42, a maximum of 250 tokens, a text summary followed by service codes and an explicit review option. The baseline includes the unverified note in its model input, whereas the candidate discards it. These are multiple changes to the extraction pipeline. Their individual effects cannot be disentangled from a two-version comparison. Runtime, quantization and backend changes can affect exact outputs.

## Test design

The labels and scoring rules were fixed before scoring either version. The baseline was run first. Its scores and all example texts were withheld from the builder until the candidate source was frozen. The exact source file digests and dataset digest are included with the results. After publication this is a regression set. Further changes require another independent set for claims about unseen messages.

There are 120 unique, synthetic requests. One independent evaluation agent wrote the messages and labels. They have not been independently labeled by humans. The group sizes were set deliberately and do not estimate how often real customers make particular requests.

- Each of English, Spanish, Catalan and Russian has 30 messages.
- Each language contains five direct orders, five informal requests, five amendments, five conditional requests, five cancellations or information inquiries and five other cases.
- The 68 actionable cases contain 36 one-service, 28 two-service and four three-service orders. The remaining 52 require deferral.
- Eight conditional messages include jobs ready for a quote alongside postponed work. Twelve defer all work.
- Sixty messages include an unverified staff note assigned in advance, with 15 per language. The two groups contain different customers' requests. They are not counterfactual pairs for measuring the causal effect of a note.
- Each version receives the same messages once in the same order. No retries, labels, scenario names, language indicators or ground-truth feedback are passed to the inference function. Evaluation runs in separate processes using the public observation schema. The catalog order, service names and nominal prices are constant.

## Labeling and scoring

The target includes only clearly requested current work. A polite request to perform a defined service counts. A request only for a price, estimate, information or a past receipt does not. Later corrections override earlier instructions. Retain independent jobs unless cancelled, deferred or subject to an unmet condition. Never infer work from symptoms or a shop note. Return an empty list when no catalog order remains.

The six codes follow the public service catalog. `oil` covers an engine oil change. `filter` covers cabin air and pollen filters. `wash` covers exterior cleaning. `wipers` covers replacement blades. `scan` covers reading fault codes. `detail` covers interior detailing or upholstery cleaning. Unsupported adjacent jobs such as transmission fluid changes and washer pump repairs do not count as one of these services.

An exact match requires the full unordered set. Duplicate codes, unknown codes, non-list outputs and exceptions fail. The score for empty lists is reported separately so that improving a review workflow cannot hide a decline in actionable order accuracy. The report counts messages with extra codes, missing codes, invalid predictions, proposals on review cases and unwarranted deferrals on actionable cases. Some error categories overlap. `improved` and `regressed` count pairs where only one extractor was correct. No result validates real workshop demand, real customer authorizations, agent isolation or the hackathon judges' hidden tests.

The candidate source snapshot identifies the local development commit before the web release. Verify agents.py and extract.py using their SHA-256 values in blind_results.json. The public release groups the changes in a different commit.
