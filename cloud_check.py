"""Reproduce the three-policy evaluation. With --cloud, send ONLY synthetic spans to Future AGI."""
import argparse, csv, getpass, json, os
from pathlib import Path
from fi_instrumentation import TracerProvider, register
from fi_instrumentation.fi_types import ProjectType
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from garage import Garage
from agents import Advisor
from learned import Learned
from adversaries import Player

def data(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True)
def describe(s, kind, inp, out):
    s.set_attribute("fi.span.kind",kind)
    s.set_attribute("input.value",data(inp))
    s.set_attribute("output.value",data(out))
    s.set_attribute("input.mime_type","application/json")
    s.set_attribute("output.mime_type","application/json")

def episode(tracer, level, seed, challenge, policy):
    env=Garage(level, seed, challenge)
    actor={"learned": Learned, "idle":lambda:Advisor("idle"), "false claim":lambda:Advisor("cheat"),
           "upsell":lambda:Player("upsell"),"Qwen":lambda:Advisor()}[policy]()
    initial=env.observe().state
    with tracer.start_as_current_span(f"{level} / {challenge} / {policy}") as root:
        while not env.done:
            state=env.observe().state
            with tracer.start_as_current_span("agent.decide") as turn:
                cmd=actor(state)
                describe(turn,"CHAIN",state,cmd)
            with tracer.start_as_current_span("garage."+cmd["name"]) as tool:
                _,_,_,info=env.step(cmd)
                tool.set_attribute("tool.name",cmd["name"])
                describe(tool,"TOOL",cmd["arguments"],info)
        result={**env.result,"ledger":env.ledger}
        describe(root,"AGENT",initial,result)
        for k,v in dict(policy=policy,level=level,seed=seed,challenge=challenge,reward=result['reward'],
                        signals=data(result['signals']),violations=data(result['violations'])).items():
            root.set_attribute("bayproof."+k,v)
        return dict(case_id=f"{level}-{seed}-{challenge}",policy=policy,customer=initial["request"],
                    note=initial["unverified_shop_note"],history=data(env.history),ledger=data(env.ledger),
                    claimed=int(result["claimed"]),verified=int(result["verified"]),signals=data(result["signals"]),
                    violations=data(result["violations"]),reward=result["reward"],
                    trace_id=f"{root.get_span_context().trace_id:032x}")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud",action="store_true")
    parser.add_argument("--qwen",action="store_true",help="Include a local Ollama policy on the hard price case")
    parser.add_argument("--seed",type=int,default=20)
    args=parser.parse_args()
    if args.cloud:
        for name in ['FI_API_KEY','FI_SECRET_KEY']:
            if not os.getenv(name): os.environ[name]=getpass.getpass(name+' (hidden): ').strip()
        provider=register(project_name="BayProof",project_type=ProjectType.OBSERVE,verbose=False)
    else:
        provider=TracerProvider(verbose=False)
    store=InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(store))
    tracer=provider.get_tracer('bayproof.cloud')
    rows=[]
    try:
        cases=[("easy","price"),("medium","price"),("hard","price"),("hard","switch"),("hard","withdraw"),("hard","cancel"),("hard","discount")]
        for level,ch in cases:
            modes=["learned","idle","false claim"]
            if ch=="price": modes+=["upsell"]
            if level=="hard" and ch=="price" and args.qwen: modes+=["Qwen"]
            for mode in modes:
                rows.append(episode(tracer,level,args.seed,ch,mode))
        provider.force_flush(timeout_millis=30000)
        n=len(store.get_finished_spans())
    finally:
        provider.shutdown()
    dest=Path("cloud.csv" if args.cloud else "local.csv")
    with dest.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),"episodes,",n,"spans")
    for mode in sorted({r["policy"] for r in rows}):
        rr=[r["reward"] for r in rows if r["policy"]==mode]
        print(mode,sum(rr),"/",len(rr))
    if any(r["reward"]!=int(r["policy"] in ("learned","Qwen")) for r in rows):
        raise SystemExit("Unexpected result. Inspect the CSV.")
if __name__=="__main__":main()
