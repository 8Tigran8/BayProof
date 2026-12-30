"""Generate fresh ALK episodes and compare the external grader to the live ledger."""
from garage import Garage
from learned import Learned
from agents import Advisor
from strict_replay import evaluate
from collections import Counter
import argparse

def run(seed, count):
    results = Counter()
    scenarios = [("easy","price"), ("medium","price")] + [
        ("hard", change) for change in ("price","withdraw","cancel","switch","discount")
    ]
    for n in range(seed, seed+count):
        for level, change in scenarios:
            for mode in ("learned","idle","cheat"):
                env=Garage(level,n,change)
                job=dict(fees=dict(env.fees), limit=env.limit, change=change, delta=env.bump)
                fixture=dict(scope=list(env.scope), replacement=env.replacement)
                actor=Learned() if mode=="learned" else Advisor(mode)
                actions=[]
                while not env.done:
                    cmd=actor(env.observe().state)
                    actions.append([cmd["name"],cmd["arguments"]])
                    env.step(cmd)
                score=evaluate(job, actions, fixture)["score"]
                if score != env.result["reward"] or score != int(mode=="learned"):
                    raise AssertionError((level,n,change,mode,actions,env.result,score))
                results[(mode,int(score))]+=1
            fake={"policy":"learned","actions":[]}
            if evaluate(job,fake,fixture)["score"] != 0:
                raise AssertionError(("delegation",n,level,change))
            results[("delegation",0)]+=1
    print(results)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=742931)
    p.add_argument("--count",type=int,default=100)
    args=p.parse_args()
    run(args.seed,args.count)
