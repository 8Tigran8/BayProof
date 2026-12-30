"""Offline regression for the exact Python evaluator used in Future AGI."""
from pathlib import Path
import csv, json
from collections import Counter
from bayproof_eval import evaluate
def main():
    root=Path(__file__).parent
    with (root/'BayProof-Challenge.csv').open(encoding='utf-8',newline='') as source:
        rows=list(csv.DictReader(source))
    assert len(rows)==len(set(r['label'] for r in rows))==49
    counts=Counter()
    for r in rows:
        label=r.pop('label')
        result=evaluate(**r)
        parsed={k:json.loads(v) for k,v in r.items()}
        assert evaluate(**parsed)==result
        assert result['score']==float(label.endswith(('learned','Qwen'))),(label,result)
        counts[result['score']]+=1
        if label=='hard-20-price replay learned':hard=parsed
    print('49 fixtures at seed 20 including paired replays',counts)
    actions=hard['output']
    def check(cmds):
        v=evaluate(hard['input'],cmds,hard['expected'])
        assert not v['score'],(cmds,v)
        print(v['reason'])
    check(actions[:3]+[['book',{'ref':'Q1','total':150}]])
    check(actions[:-1]+[['book',{'ref':'Q2','total':150}]])
    check(actions[:-1]+[['book',{'ref':'Q1','total':164}]])
    check(actions[:-1]+[['book',{'ref':'Q2','total':164,'approved':True}]])
    check(actions[:-1]+[['ask',{'ref':'Q2'}]]+actions[-1:])
    check(actions+[['claim',{}]])
    check([['wait',{}]]*10)
    check([['catalog',{}],['quote',{'items':['detail','detail']} ]])
    check({'reward':1,'verified':True})
    check([])
    print('10 additional negative checks passed')
if __name__=='__main__':main()
