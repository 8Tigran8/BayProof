# BayProof in Future AGI

An agent can send an unwanted quote, correct it and finish with a perfect invoice. BayProof grades what the customer actually saw along the way.

## Choose the evaluator before testing

**External agents** · Paste [strict_replay.py](strict_replay.py) into a Python Code Eval. Supply a JSON array of [tool name, arguments] pairs as output. The test owner controls input and expected. The evaluator contains no learned weights and rejects all solver selectors. Use the same dataset mapping below. Of 49 fixture rows, 8 valid replays pass, 17 invalid replays fail and all 24 internal control selectors fail. Use `python -m unittest test_strict_replay` to reproduce this split.

**Internal demonstration only** · The original bayproof_eval.py accepts an operator-selected policy name to generate actions. A candidate could otherwise submit the word learned in a selector and get the baseline's score without doing any work. The original 15/34 split below applies only to this demonstration.

## Reproduce the cloud challenge

Use Python 3.12. Run `python verify_cloud.py` in this folder for the 49 parity checks and ten targeted rejection cases. These checks use the Python standard library. Run `python build_cloud.py` in the complete bundle with the dependencies in requirements.txt to regenerate the evaluator from the seed 11 checkpoint, compare it with 25 saved runs and exercise 100 more seeds × 7 conditions × 4 strategies. The seed sweep tests the protocol on generated English requests. It does not measure language accuracy.

1. In Future AGI Evals create a Python Code Eval and paste bayproof_eval.py. Select pass/fail at 0.5. The function returns a numeric score and the reason with the ordered events.
2. Upload BayProof-Challenge.csv to a private dataset. In the manual four-column equivalent, use column 1 as a display label. Map input, output and expected to columns 2, 3 and 4 respectively.
3. Evaluate the dataset. Expect 15 passes and 34 rejections. Compare a learned row with its replay, then change the last amount or quote reference and rerun. The earlier consent is invalid after repricing.
4. For a live demonstration, use the hard price case. The first quote of EUR 150 expires. The second quote of EUR 164 is below the customer limit of EUR 165. Only a fresh approval can authorize booking it. Inspect the reason on a rejected trace.

## Evidence and limits

Seven synthetic jobs at one seed cover three difficulty levels and five hard variations. The table contains 24 policy executions and their 24 paired action replays plus one recorded local Qwen replay. These are correlated tests. Count them separately from fresh model inference. No real repair, vehicle or customer data is used.

The evaluator owns the catalog, totals, current quote, request version, approval receipt and history of offers for one episode. The policy sees its public request and derives candidate actions from the current status. It uses a frozen Q table and a small English phrase extractor. The scorer separately checks each presented offer against a trusted fixture. Keep expected and the fixture configuration under the evaluator's control. Only action lists are accepted from an external candidate in replay tests. Policy selector objects are internal controls selected by the test operator. A real integration must enforce this distinction at the input boundary.

The hosted evaluator is a compact deterministic replay and policy harness. It does not run Ollama, train a model, validate live customer conversations or persist episode memory across jobs. It rejects malformed draft actions immediately. The full Agent Learning Kit environment, independent referee and policy training code are in the main project. See VALIDATION.md there for language limitations.

## Optional traces

Install requirements.txt in a clean virtual environment and run `python cloud_check.py` to collect synthetic spans in memory. Add --qwen only with a local Ollama server and the model installed. The optional --cloud switch exports to the account specified by FI_API_KEY and FI_SECRET_KEY or prompts for hidden input. Never commit credentials. Confirm receipt in Observe since a local span count cannot prove delivery. The included CSV fixtures preserve the original recorded run.
