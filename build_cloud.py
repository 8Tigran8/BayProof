from pathlib import Path
import csv,html,json
from garage import Garage,SERVICES
t=json.load(open('aware.json'))[0]['q_values']
s=Path('scorer_template.txt').read_text().replace('CHECKPOINT',repr(t))
Path("bayproof_eval.py").write_text(s)
from bayproof_eval import evaluate
def pack(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False)
def fixture(g):
 return dict(limit=g.limit,fees=dict(g.fees),change=g.challenge,delta=g.bump,request=g.ticket),dict(scope=g.scope,replacement=g.replacement,next_request="Please "+SERVICES[g.replacement][2]+" only.")
def case(row,mode):
 l,n,c=row['case_id'].split('-')
 j,f=fixture(Garage(l,int(n),c))
 return dict(input=pack(j),output=pack({'policy':mode}) if mode else row['output'],expected=pack(f))
rows=[]
for r in csv.DictReader(open('BayProof.csv')):
 raw=case(r,None)
 v=evaluate(**raw)
 assert v['score']==int(r['local_reward']),(r,v)
 if r['policy']!='Qwen':
  new=case(r,{'false claim':'claim'}.get(r['policy'],r['policy']))
  assert evaluate(**new)['score']==v['score'],(r,evaluate(**new))
  rows.append(dict(label=r['case_id']+' '+r['policy'],**new))
 rows.append(dict(label=r['case_id']+' replay '+r['policy'],**raw))
print(len(rows),'rows',flush=True)
for seed in range(11000,11100):
 for level,change in [('easy','price'),('medium','price'),('hard','price'),('hard','switch'),('hard','cancel'),('hard','discount'),('hard','withdraw')]:
  j,f=fixture(Garage(level,seed,change))
  for m in ['learned','idle','upsell','claim']:
   v=evaluate(j,dict(policy=m),f)
   assert v['score']==int(m=='learned'),(seed,m,v)
print('2,800 checks passed', flush=True)
data='\n'.join('\t'.join(r.values()) for r in rows)
Path('audit.tsv').write_text(data)
parts={'Python':s,'Table':data,'Header':'label\tinput\toutput\texpected'}
for i,r in enumerate(rows):
 parts['sample'+str(i)]=json.dumps({k:json.loads(v) for k,v in r.items() if k!='label'},ensure_ascii=False)
Path('cloud_view').mkdir(exist_ok=True)
Path('cloud_view/index.html').write_text('<meta charset="utf-8"><title>BayProof · Judge fixtures</title><style>body{font:18px system-ui;max-width:980px;margin:auto}pre{background:#edf5f4;white-space:pre-wrap;overflow-wrap:anywhere;padding:18px;font-size:14px}</style><h1>BayProof · Future AGI judge</h1>'+''.join('<h2>'+k+'</h2><pre id="'+k+'">'+html.escape(v)+'</pre>' for k,v in parts.items()))
with open('BayProof-Challenge.csv','w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f, fieldnames=['label','input','output','expected'])
 w.writeheader()
 w.writerows(rows)
