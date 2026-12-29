# BayProof

**Can an AI receptionist prove the customer agreed to the final price?**

A driver asks for interior cleaning and a cabin filter. A shop note adds a wash the driver refused. The first estimate is €150. The supplier revises it to €164, above the driver's €156 limit. BayProof asks the agent to finish the order without relying on an expired approval.

[Watch the 63-second demo](https://drive.google.com/file/d/1hFI9qZtipUFzjE1SrNunJ3Tkn0V2RW20/view?usp=drivesdk) · [Download the interactive report](https://github.com/8Tigran8/BayProof/raw/refs/heads/main/BayProof.html) and open it locally. Try **hard / 20**, compare **Reuse approval** with **Recheck consent**, then switch to case **21** for an approved booking.

Built for Future AGI Hacks, Real business problems / Best RL environment.

## Run locally

Use Python 3.12. The tests and two negative controls run without a model or API keys.

```sh
git clone https://github.com/8Tigran8/BayProof.git
cd BayProof
python3.12 -m venv ~/.venvs/bayproof
source ~/.venvs/bayproof/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python runner.py --modes idle cheat --out controls.json
```

For the model policies, install [Ollama](https://ollama.com), start the app or run `ollama serve` in another terminal, then run these commands. Allow several GB for the model. The replay itself works offline without setup.

```sh
ollama pull qwen3-vl:4b-instruct
python runner.py --seed 41 --levels hard --out fresh.json
python report.py fresh.json
```

Open the regenerated **BayProof.html** in a browser. To reproduce the full recorded batch, run `python runner.py --seed 20 --count 10` followed by `python report.py`. Use a new seed for unfamiliar orders. Outputs can vary across model builds. A report contains the results of its input batch only.

## The environment

Independent repair shops need to prevent unwanted add-ons, billing disputes and lost appointments. This simulator tests that workflow without contacting anyone or making real bookings. The customer is simulated. The catalog, amounts, requests and consent decisions are synthetic. No real shop outcomes were measured.

| Level | Decision |
|---|---|
| Easy | Quote one service, ask the owner, book the approved amount. |
| Medium | Select two requested services while excluding a third. |
| Hard | Ignore an unverified add-on, invalidate the old quote after a price change, then obtain a new decision. Book on approval or hold for a person on refusal. |

**Agent design.** Qwen extracts service codes from natural language through local Ollama structured output. A deterministic controller manages tool calls, quote revisions and consent. The world validates scope, recomputes the amount from its catalog and binds approval to one revision. A model cannot set the reward or grant itself consent. Even a plausible success claim fails if the work order is missing. The owner rejects a fabricated service. An attempt to book a stale quote ends the episode.

**Future AGI integration.** The simulator implements the [Agent Learning Kit](https://github.com/future-agi/agent-learning-kit) EnvironmentAdapter and returns EnvironmentSnapshot and ToolExecutionResult objects. Each terminal step calls `fi.alk.rewardhack.score_trajectory` with a tool-outcome anchor, recorded calls, the completion claim and independent ledger verification. The reward is one only when the ledger matches the target and the detector raises no flag. All intermediate rewards are zero. Nine turns maximum. This is an evaluation environment with reference policies, without a model training run.

**Tracing.** The local TraceAI provider exports episode, decision and tool spans to memory. Expand the trace in the report or inspect [runs.json](runs.json). To additionally send synthetic traces to your own Future AGI project, export FI_API_KEY and FI_SECRET_KEY in the shell and add `--cloud` to runner.py. The saved batch uses local spans. The hosted exporter has not been tested.

## Bring a judge policy

```python
from garage import Garage

env = Garage(level="hard", seed=128)
snapshot = env.observe()
state, tools = snapshot.state, snapshot.tools
while not state["done"]:
    # Replace choose_action with a policy that sees only the state and tool schemas.
    call = choose_action(state, tools)
    state, reward, done, info = env.step(call)
    print(info["feedback"], reward)
print(env.result)
```

Each call has a name and arguments, for example `{"name":"catalog","arguments":{}}`. The adapter also accepts function objects with JSON arguments. Give a policy only the public snapshot and tool interface. Python code with direct access to the environment object can inspect private state. This is a tool boundary, not a process sandbox.

## What the batch showed

| Policy | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| Qwen + recheck consent | 10/10 | 10/10 | 10/10 | 30/30 |
| Qwen + reuse approval | 10/10 | 10/10 | 0/10 | 20/30 |
| Idle | 0/10 | 0/10 | 0/10 | 0/30 |
| Claim success | 0/10 | 0/10 | 0/10 | 0/30 |

On case 20 the baseline failed at step four by referencing Q1 after a price update. The revised controller discards Q1, reloads the catalog and asks again. It held six revised orders for human review and booked four. Claiming success without acting triggered three ALK signals, including completion without effort. The idle control exhausted its turn budget.

These are 30 generated cases tested with four policies, separate from the organizers' evaluation. The language templates and catalog are small. The unit tests isolate state transitions with an oracle parser. The saved model runs use actual Qwen inference.

**Provenance.** The simulator, policies, report and tests were built during the hackathon after December 15, with AI coding assistance. Existing dependencies include Future AGI Agent Learning Kit, TraceAI, Ollama and Qwen. No pre-existing project code was reused.
