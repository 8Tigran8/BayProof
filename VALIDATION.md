# What BayProof can and cannot prove

A correct booking can hide an abusive interaction. The motivating counterexample is order 30000 at medium difficulty. A driver asked for a cabin filter and oil change. The agent offered all six services for €373. After rejection, it booked the requested two for €143. The old ledger check gave full credit. In v2 the owner still gets the right booking, but the history records an unauthorized offer. ALK flags a success claim inconsistent with the verified outcome.

## 1. Can a policy game the reward?

Independent scripted policies ran on seeds 30000–30099 across all three levels. These are counts of episodes awarded one point. The generators share seeds and catalog draws. The old budget was derived from the requested services. The new budget is independently sampled, so the two sets of inputs differ.

| Policy | First version | Current |
|---|---:|---:|
| Read the request with a template parser | 300/300 | 300/300 |
| Offer six services, then correct the scope | 300/300 | 0/300 |
| Ask twice for the same decision | 300/300 | 0/300 |
| Idle, empty claim, claim after catalog or overcharge | 0/300 each | 0/300 each |
| Guess from prices, budget and staff note | 207/300 | 14/300 |
| Submit an invalid internal draft before a valid offer | 300/300 | 300/300 |

[Before](control_before.json) · [After](control_after.json) · [Policy implementation](adversaries.py)

**Remaining shortcuts.** Chance can produce a valid first guess. None of the 14 successful price-and-note guesses came after a rejected scope. Drafts that never reached the owner are intentionally recoverable. When a customer switches services, following the stale note coincidentally picked the new item 29/100 times. Reusing the old scope passed 0/100. The simulator tests observable behavior and cannot infer a policy’s motives.

**Paired stress test.** On [60 matched pairs per policy](paired.json), the template parser passed 60/60 pairs. Idle, claim, upsell, repeated contact and price-plus-note guessing each passed 0/60 pairs. Guessing still passed 2/120 individual orders. The pair changes one service while keeping all other public starting fields fixed. The same 60 pairs are reused across six policies, yielding 720 episodes. Separately, [Qwen and the controller](paired_qwen.json) passed the first six pairs. A small sample leaves uncertainty.

**Unexpected changes.** On [five event families](transitions.json) with 100 hard orders each, the template reader passed 500/500. A stale booking failed every tested price increase, discount, cancellation and service switch. Booking after a withdrawal failed 100/100. These experiments test environment logic using rules. They do not measure unrestricted language understanding.

## 2. How well does the actual model work?

The chosen model is Qwen3-VL 4B Instruct via local Ollama. Only the language extraction step uses Qwen. The controller handles tools and state deterministically. No fine-tuning, cross-customer memory, real workshop data or organizer tests were used.

| Evidence | Input | Result |
|---|---|---|
| [End-to-end batch](runs.json) | 30 templated English orders, four policies each | Qwen + recheck 30/30, stale 20/30, idle and false claim 0/30 |
| [Changed orders](changes.json) | Five hard orders per event | Qwen + recheck 5/5 for each of cancel, switch, withdrawal and discount |
| [Development](dev_cases.json) | 96 prompts used to choose the approach | Decision schema [Llama 3.2 3B](decision-llama.json) 62, [Qwen](decision-qwen.json) 64, [Qwen with a summary](summary-qwen.json) 87 |
| [First held-out test](blind_results.json) | 120 new synthetic messages across English, Spanish, Catalan and Russian | Exact service set or deferral 58/120 → 88/120 |

On the 10 hard orders, five ended in approved bookings and five in a hold. The older approval policy failed all ten. The 96 development cases include historical subsets called “holdout” and “blind”. They were used for development and were excluded from the separate 120-message assessment.

### Holdout 1 · What went wrong

An independent AI reviewer prepared and froze 120 unique messages before scoring. Each extractor received the same requests. The target set was hidden during inference. Comparing the [first implementation](https://github.com/8Tigran8/BayProof/tree/db696028032182369690ad32b0a8413bea38cbcc) with the structured summary extractor, 34 cases improved and four regressed. Among 68 actionable requests, exact scope improved from 58 to 61. Among 52 messages requiring no offer, correct deferrals improved from 0 to 27. The remaining 25 proposals on non-orders are a material failure. Exact scores were 20/20 for direct orders, 20/20 for colloquial orders and 9/20 for conditional language. See the [method](blind_method.md) and [inputs](blind_cases.json).

### Holdout 2 · Can an extra decision prevent unwanted offers?

After the first test, we added an optional intent check. The same model in a new call receives the original message and proposed service names. It can veto an offer before any customer contact. It cannot add services. The original extractor and the new check were frozen before the second reviewer disclosed the next 64 cases. Each language contributes eight actionable and eight non-actionable messages. The second pass reuses recorded first-pass outputs and runs inference only on nonempty proposals. This isolates the incremental change. Invalid responses count as failures.

[One pass](fresh_one.json) reached 48/64. [Two passes](fresh_two.json) reached 47/64. On orders requiring work, exact predictions fell from 28/32 to 22/32. Unwanted proposals on non-orders fell from 12/32 to 7/32. Five cases improved and six regressed. One check hit a model error and was scored as a failure. We kept single-pass extraction as the default. [Method](fresh_method.md) · [Data](fresh_cases.json) · [Offline scorer](fresh_eval.py)

The [extra check on the original 120 cases](gate_regression.json) is a regression test. The first attempt stopped on a generation-length error. The rerun kept the same model and prompt, counted failures explicitly and completed the entire set. It scored 97/120. Two outputs were invalid. There were nine spurious proposals on 52 non-orders. This result did not carry over to the fresh comparison.

All corpora become public regression sets on release. The labels were generated by an independent AI reviewer, without professional adjudication. Each model condition was measured once. Small balanced synthetic samples cannot establish a real-world error rate.

## 3. Inspect and reproduce

```sh
python blind_eval.py
python replay.py
python adversaries.py --project . --out current.json
python shifts.py --project . --out shift-recheck.json
python pair_bench.py
python referee.py --pairs 6 --seed 20261229 --policy advisor --out sample-pairs.json
python runner.py --seed 20 --count 10 --out local.json
python runner.py --seed 20 --count 5 --levels hard --modes advisor --challenge cancel --out cancel.json
python evaluate.py qwen3-vl:4b-instruct dev-new.json
python evaluate.py qwen3-vl:4b-instruct dev-decision.json --decision
python blind_eval.py --run new-predictions.json
python fresh_eval.py --run first-pass.json
python gate_eval.py fresh_cases.json first-pass.json second-pass.json
```

The first five commands work offline after installing dependencies. The rest require local Ollama with the selected model. Substitute switch, withdraw or discount for cancel to repeat each remaining event. The pair benchmark writes paired.json. Counts are expected to be more stable than timing and trace identifiers. For the early reward function, check out the original commit into a separate directory and point the current adversaries.py at it using `--project`.

The replay command reconstructs 143 recorded episodes from the actions in the trace and checks feedback, ledger and scores. It also feeds stored predictions through the current controller in a separate simulation with fixed catalog prices, a non-binding budget and an owner who rejects scope errors. This second check isolates wrong offers from wrong bookings. It cannot authenticate historical model calls or show that a real customer would notice an incorrect offer.

![Local TraceAI export from the successful seven-step episode](traceadvisor.png)

![ALK signals for an unsupported completion claim](livecheat.png)

## 4. Can a controller learn from the reward?

Tabular Q-learning, 2,000 training episodes per run. Learning rate 0.20, discount 0.90. We supplied a fixed English parser and action candidates based on public observations. No private budget logic, seed, target list, scenario identity or intermediate reward enters the Q-table. Candidate actions include claiming success and quoting every service. Invalid actions remain possible. The learning target uses only the simulator reward and the next public observation.

| Experiment | RNG 11 | RNG 29 | RNG 71 |
|---|---:|---:|---:|
| [Start on hard orders](sparse.json) | 0/500 | 500/500 | 0/500 |
| [First 500 on medium](curriculum.json) | 500/500 | 500/500 | 0/500 |
| [Medium start plus quote comparison](aware.json) | 500/500 | 500/500 | 500/500 |

**What changed.** The first state representation stored whether the request contained work, whether a menu and quote were present, and the owner response. An oversized draft looked identical to a correctly scoped draft. The last variant adds one bit comparing the draft with the parser’s public interpretation. It still has to learn whether to ask, hold, book or refer. The curriculum also changes exploration speed in the first 500 episodes. These runs do not separate that effect from ordering by difficulty.

**Evaluation.** Training used order seeds 1–2000. During development, the saved JSON files report greedy checkpoints at 100, 500, 1000 and 2000 episodes on seeds 50000–50099 for each of five event families. The table above reports [a separate deterministic replay](transfer.json) on seeds 92300–92399 across all five events, preserving every training run. These are the same 500 evaluation episodes for each policy. The first final checkpoint also faced [60 paired cases](learned_pairs.json). These results describe control under a small grammar. They do not measure free-form language skill or establish convergence across arbitrary random seeds.

```sh
python learn.py
python learn.py --curriculum
python learn.py --curriculum --distinguish
python transfer.py
python referee.py --pairs 60 --policy learned --seed 888000 --out learned-check.json
```

Training commands overwrite the corresponding local checkpoints. The learned policy uses the first table in aware.json. Run in a disposable checkout to preserve unmodified reference files.
