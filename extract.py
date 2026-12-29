"""Model sees only the customer and the public catalog, never the expected labels."""
import json
import urllib.request

def structured(model, system, request, schema):
    payload = {"model": model, "system": system, "prompt": json.dumps({"customer":request},ensure_ascii=False),
               "stream":False,"format":schema, "options":{"temperature":0,"num_predict":250,"seed":42}}
    url=urllib.request.Request("http://127.0.0.1:11434/api/generate", json.dumps(payload).encode(),
                              {"Content-Type":"application/json"})
    with urllib.request.urlopen(url,timeout=60) as r:
        result=json.load(r)
        if result.get("done_reason")=="length":
            raise ValueError("Incomplete inference")
        return json.loads(result["response"])

def infer(state, model):
    menu={key:entry["name"] for key,entry in state["menu"].items()}
    schema={"type":"object","properties":{
        "current_order":{"type":"string"},
        "items":{"type":"array","maxItems":len(menu),"items":{"type":"string","enum":list(menu)+["review"]}}},
        "required":["current_order","items"],"additionalProperties":False}
    instruction=(
        "Translate the customer's final service order into plain English, then list the matching codes. "
        "Only include definite work requested now. Respect exclusions, corrections and cancellations. "
        "If one item is postponed, keep the others. Never infer extra work. "
        "When only asking for information, undecided, cancelling all, or outside this catalog, use ['review']. "
        "For example: 'Replace blades and wash. Never mind the wash.' means replace wipers only. "
        "Interior or upholstery cleaning = detail. Exterior cleaning = wash. "
        "Read error codes = scan. Cabin or pollen filter = filter. Catalog: "+json.dumps(menu))
    result=structured(model,instruction,state["request"],schema)
    return [] if "review" in result["items"] else result["items"]
